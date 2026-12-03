from picamera2 import Picamera2, MappedArray
from picamera2.encoders import MJPEGEncoder, H264Encoder
from picamera2.outputs import FileOutput, CircularOutput2
from libcamera import controls

from datetime import datetime
from collections import deque

import io
import os
import subprocess
import time

from threading import Condition, Lock, Thread

from config import (
    CAPTURE_DIR, FRAME_BUFFER_SECONDS, FRAME_BUFFER_FPS, MAIN_VIDEO_DIR,
    CAMERA_FPS, STREAM_FPS, STREAM_BITRATE, STREAM_WIDTH, STREAM_HEIGHT,
    VIDEO_BITRATE,
)
import video_files

stream_active = False
shutting_down = False


# STREAMING OUTPUT
class StreamingOutput(io.BufferedIOBase):

    def __init__(self):
        self.frame = None
        self.condition = Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()

        return len(buf)


# Recebe os frames vindos da stream de baixa resolucao ("lores")
stream_output = StreamingOutput()

# CAMERA E ESTADO
picam2 = Picamera2()
encoder = MJPEGEncoder(bitrate=STREAM_BITRATE)
camera_lock = Lock()

# ENCODER DE VIDEO DA STREAM "main"
# Ha um so' encoder H264 para tudo o que precisa de video real: a
# gravacao manual do header e o buffer circular dos takes de deteccao.
# O Picamera2 deixa um encoder ter varias saidas ao mesmo tempo, por
# isso as duas coisas correm em simultaneo sem duplicar hardware. O
# encoder so' arranca quando aparece a primeira saida e para quando sai
# a ultima. E' separado do encoder MJPEG do stream ao vivo, que usa a
# stream "lores" e continua a funcionar em paralelo.
#
# iperiod: um keyframe por segundo. Um take do buffer circular so' pode
# comecar num keyframe, por isso isto limita a 1 segundo o erro no
# inicio do take (para tras, nunca para a frente).
video_encoder = H264Encoder(bitrate=VIDEO_BITRATE, repeat=True, iperiod=CAMERA_FPS)
_video_encoder_running = False
_video_outputs = []

video_recording = False

# Caminho FINAL do video (<nome>.mp4). Enquanto grava, o ffmpeg escreve
# no fragmentado correspondente (<nome>_frag.mp4, ver video_files.py).
video_recording_path = None

# Hora de inicio da gravacao (time.time()), para o cronometro no botao.
# None quando nao ha gravacao em curso.
video_recording_started_at = None

# Processo ffmpeg que recebe o H264 por pipe e escreve .mp4 fragmentado
# (ver start_video_recording). None quando nao ha gravacao em curso.
_video_ffmpeg_process = None

# Saida da gravacao manual no encoder de video. None quando nao ha
# gravacao em curso.
_video_recording_output = None

# BUFFER CIRCULAR E TAKES (deteccao continua em video)
# O buffer circular guarda em RAM os ultimos segundos de video; o take
# e' o ficheiro que se abre a partir dele quando ha uma deteccao.
circular_output = None
take_path = None
take_started_at = None
_take_ffmpeg_process = None

# Hora (time.time()) a que o buffer circular arrancou, e hora a que o
# video do take atual comeca (ja contando com os segundos do buffer).
_circular_started_at = None
_take_video_start_time = None

# BUFFER DE FRAMES EM MEMORIA (so usado no modo combinado)
# Guarda os ultimos FRAME_BUFFER_SECONDS segundos de frames da stream
# "main", sem correr nenhum modelo neles -- so para o combined_controller
# ter imagens de antes do momento exato da deteccao acustica. O deque
# com maxlen descarta sozinho o frame mais antigo quando enche.
frame_buffer = deque(maxlen=FRAME_BUFFER_SECONDS * FRAME_BUFFER_FPS)
frame_buffer_lock = Lock()
frame_buffer_active = False
frame_buffer_thread = None


# SAUDE DA CAMARA (lida pelo sensor_monitor.py)
# A cada frame guarda-se a hora; uma vez por segundo mede-se tambem o
# brilho medio da imagem "lores", para detetar uma imagem preta (mau
# contacto no cabo). E' so' leitura: nao muda nada na imagem.
_last_frame_time = None
_last_brightness = None
_last_brightness_check = 0.0


def _on_camera_frame(request):
    global _last_frame_time, _last_brightness, _last_brightness_check

    now = time.time()
    _last_frame_time = now

    if now - _last_brightness_check < 1.0:
        return

    _last_brightness_check = now

    try:
        with MappedArray(request, "lores") as mapped:
            # Imagem YUV420: as primeiras STREAM_HEIGHT linhas sao o
            # plano Y (brilho). Um pixel em cada 16 chega para a media.
            luminance = mapped.array[:STREAM_HEIGHT:16, ::16]
            _last_brightness = float(luminance.mean())
    except Exception as e:
        print("Warning: could not measure camera brightness:", e)


# Devolve a hora do ultimo frame e o ultimo brilho medido (None se a
# camara ainda nao entregou nenhum frame).
def get_camera_health():
    return {
        "last_frame_time": _last_frame_time,
        "brightness": _last_brightness,
    }


# Configura e arranca a camera com duas streams:
# - "main"  em resolucao mais alta, usada para fotos/classificacao.
# - "lores" em resolucao mais baixa, usada so para o stream ao vivo.
# FrameDurationLimits limita a 15fps, para o pipeline nao acumular atraso.
def start_camera():
    config = picam2.create_video_configuration(
        main={"size": (1640, 1232)},
        lores={"size": (STREAM_WIDTH, STREAM_HEIGHT), "format": "YUV420"},
        buffer_count=4
    )

    picam2.configure(config)

    # Chamada pelo picamera2 a cada frame (ver _on_camera_frame).
    picam2.post_callback = _on_camera_frame

    picam2.set_controls({
        "AfMode": controls.AfModeEnum.Continuous,
        "FrameDurationLimits": (1_000_000 // CAMERA_FPS, 1_000_000 // CAMERA_FPS)
    })

    picam2.start()
    time.sleep(2)

    print(f"Camera iniciada (main: 1640x1232, lores: {STREAM_WIDTH}x{STREAM_HEIGHT})")


# Para a camera de forma segura, ignorando erros se ja estiver parada.
def stop_camera():
    global stream_active

    print("A parar camera...")

    if stream_active:
        try:
            picam2.stop_encoder(encoder)
        except Exception as e:
            print("Aviso ao parar o stream:", e)
        stream_active = False

    try:
        picam2.stop()
    except Exception as e:
        print("Aviso ao parar a camera:", e)

    print("Camera parada.")


# Liga o encoder MJPEG do stream ao vivo. A camera ja tem de estar
# a correr (start_camera ja foi chamado no arranque da app).
def start_stream():
    global stream_active

    if stream_active:
        return

    picam2.start_encoder(encoder, FileOutput(stream_output), name="lores")
    stream_active = True

    print("Stream ligado.")


# Desliga o encoder MJPEG do stream ao vivo, sem parar a camera
# (as fotos e o autofocus continuam a funcionar normalmente).
def stop_stream():
    global stream_active

    if not stream_active:
        return

    picam2.stop_encoder(encoder)
    stream_active = False

    print("Stream desligado.")


# GERAR STREAM (le sempre da stream "lores")
# O wait() tem um limite de tempo (1s) para o ciclo nunca ficar preso
# para sempre - assim, quando a app esta a desligar, este generator
# consegue sair sozinho, em vez de bloquear o desligar do uvicorn.
# Envia no maximo STREAM_FPS frames por segundo, e envia sempre o mais
# recente: se a ligacao for lenta, os frames pelo caminho vao-se
# acumulando e o que se ve fica cada vez mais atrasado. Deitar fora
# frames a mais e' preferivel a ver a imagem de ha' dez segundos.
def generate_frames():
    minimum_interval = 1.0 / STREAM_FPS
    last_sent_time = 0.0

    while not shutting_down:
        try:
            with stream_output.condition:
                notified = stream_output.condition.wait(timeout=1.0)

            if not notified:
                continue

            # Ainda nao passou o intervalo minimo: este frame e' deitado
            # fora e espera-se pelo seguinte. Nao ha fila nenhuma -- o
            # StreamingOutput guarda so' o ultimo frame que chegou.
            now = time.time()

            if now - last_sent_time < minimum_interval:
                continue

            # O frame so' e' lido aqui, ja' depois de decidir enviar: se
            # a camara produziu outro entretanto, vai esse, o mais
            # recente.
            with stream_output.condition:
                frame = stream_output.frame

            if frame is None:
                continue

            last_sent_time = now

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: "
                + str(len(frame)).encode()
                + b"\r\n\r\n"
                + frame
                + b"\r\n"
            )

        except Exception as e:
            print("ERRO no stream:", e)
            time.sleep(0.1)


# Sinaliza a todos os generate_frames() ativos para saírem do ciclo.
def signal_shutdown():
    global shutting_down
    shutting_down = True


# FOTO (usa sempre a stream "main", em alta resolucao,
# para dar melhores imagens aos modelos de classificacao)
def capture_photo():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"photo_{timestamp}.jpg"
    filepath = os.path.join(CAPTURE_DIR, filename)

    with camera_lock:
        picam2.capture_file(filepath, name="main")

    print("Foto guardada:", filepath)

    return filename


# CICLO DO BUFFER DE FRAMES: captura um frame por segundo (aprox.) da
# stream "main" e guarda-o no deque com a hora a que foi tirado. Corre
# numa thread propria, so enquanto frame_buffer_active for True.
def _frame_buffer_loop():
    interval = 1.0 / FRAME_BUFFER_FPS

    while frame_buffer_active:
        timestamp = datetime.now()

        with camera_lock:
            frame_array = picam2.capture_array("main")

        with frame_buffer_lock:
            frame_buffer.append((timestamp, frame_array))

        time.sleep(interval)


# Arranca o buffer de frames em memoria, se ainda nao estiver a correr.
def start_frame_buffer():
    global frame_buffer_active, frame_buffer_thread

    if frame_buffer_active:
        return

    frame_buffer_active = True
    frame_buffer_thread = Thread(target=_frame_buffer_loop, daemon=True)
    frame_buffer_thread.start()

    print("Buffer de frames iniciado.")


# Para o buffer de frames em memoria e esvazia-o.
def stop_frame_buffer():
    global frame_buffer_active

    frame_buffer_active = False

    with frame_buffer_lock:
        frame_buffer.clear()

    print("Buffer de frames parado.")


# Devolve uma copia da lista atual de frames em buffer (timestamp, array),
# da mais antiga para a mais recente. Usada pelo combined_controller no
# momento em que uma deteccao acustica dispara.
def get_buffered_frames():
    with frame_buffer_lock:
        return list(frame_buffer)


# AUTOFOCUS PONTUAL
def run_autofocus():
    print("A executar autofocus...")

    with camera_lock:
        picam2.autofocus_cycle()

    print("Autofocus terminado.")


# SAIDAS DO ENCODER DE VIDEO
# Uma saida acrescentada com o encoder ja a correr tem de ser arrancada
# a mao: o Picamera2 so' arranca sozinho as saidas que ja existiam
# quando o encoder arrancou.
def _add_video_output(output):
    global _video_encoder_running

    _video_outputs.append(output)

    with camera_lock:
        if _video_encoder_running:
            output.start()
            video_encoder.output = list(_video_outputs)
        else:
            picam2.start_encoder(video_encoder, list(_video_outputs), name="main")
            _video_encoder_running = True


def _remove_video_output(output):
    global _video_encoder_running

    if output not in _video_outputs:
        return

    _video_outputs.remove(output)

    with camera_lock:
        if len(_video_outputs) > 0:
            video_encoder.output = list(_video_outputs)
            output.stop()
        else:
            # O stop_encoder para todas as saidas que ainda tenha.
            picam2.stop_encoder(video_encoder)
            _video_encoder_running = False


# Arranca um ffmpeg que recebe H264 pelo stdin e escreve um .mp4
# fragmentado (ver o comentario da gravacao manual, mais abaixo, e o
# video_files.py). Devolve o processo.
def _start_fragmented_ffmpeg(fragment_path):
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "h264", "-r", str(CAMERA_FPS), "-i", "-",
        "-c", "copy",
        "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        "-f", "mp4", fragment_path
    ]
    return subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)


# Fecha o ffmpeg de uma gravacao: fecha-lhe o stdin e espera que ele
# acabe de escrever o ficheiro.
def _finish_ffmpeg(ffmpeg_process):
    try:
        ffmpeg_process.stdin.close()
    except Exception as e:
        print("Aviso ao fechar o ffmpeg:", e)

    try:
        ffmpeg_process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        print("Aviso: ffmpeg nao terminou a tempo, a forcar.")
        ffmpeg_process.kill()


# BUFFER CIRCULAR DE VIDEO
# Guarda em RAM os ultimos segundos de video ja comprimido. Nada vai
# para a pen enquanto nao houver deteccao: quando ha, start_take()
# abre um ficheiro que comeca com o que esta guardado no buffer, ou
# seja, com o que se passou ANTES da deteccao.
def start_circular_buffer(buffer_seconds):
    global circular_output, _circular_started_at

    if circular_output is not None:
        # Ja esta a correr: so' ajusta a duracao (pode mudar a quente).
        circular_output.buffer_duration_ms = int(buffer_seconds * 1000)
        return

    circular_output = CircularOutput2(buffer_duration_ms=int(buffer_seconds * 1000))
    _add_video_output(circular_output)
    _circular_started_at = time.time()

    print(f"Buffer circular de video iniciado ({buffer_seconds}s).")


def stop_circular_buffer():
    global circular_output, _circular_started_at

    if circular_output is None:
        return

    # Um erro ao fechar o take nao pode impedir o buffer de parar.
    if is_take_active():
        try:
            stop_take()
        except Exception as e:
            print("Warning: error closing take while stopping the circular buffer:", e)

    output_to_remove = circular_output
    circular_output = None
    _remove_video_output(output_to_remove)
    _circular_started_at = None

    print("Buffer circular de video parado.")


def get_circular_buffer_seconds():
    if circular_output is None:
        return 0

    return circular_output.buffer_duration_ms / 1000


# TAKES
# Comeca a escrever um take. O ficheiro comeca com o conteudo do buffer
# circular (os segundos antes da deteccao) e continua a receber video
# ate stop_take(). output_path e' o caminho final .mp4; enquanto grava,
# o ffmpeg escreve no fragmentado correspondente.
def start_take(output_path):
    global take_path, take_started_at, _take_ffmpeg_process, _take_video_start_time

    if circular_output is None:
        raise RuntimeError("O buffer circular nao esta a correr")

    if take_path is not None:
        raise RuntimeError("Ja esta a gravar um take")

    fragment_path = video_files.get_fragment_path(output_path)
    _take_ffmpeg_process = _start_fragmented_ffmpeg(fragment_path)

    circular_output.open_output(FileOutput(_take_ffmpeg_process.stdin))

    take_path = output_path
    take_started_at = time.time()

    # O video comeca no que ja esta no buffer: os ultimos N segundos, ou
    # menos, se o buffer arrancou ha menos tempo do que isso.
    buffer_seconds = circular_output.buffer_duration_ms / 1000
    _take_video_start_time = take_started_at - buffer_seconds

    if _circular_started_at is not None and _circular_started_at > _take_video_start_time:
        _take_video_start_time = _circular_started_at

    print("Take iniciado:", fragment_path)
    return output_path


# Hora (time.time()) aproximada a que comeca o video do take atual. A
# margem de erro e' de ~1 s, porque o take so' pode comecar num keyframe.
def get_take_video_start_time():
    return _take_video_start_time


# Fecha o take e devolve o caminho do .mp4 final (ja convertido, para
# aparecer logo no historico). Devolve None se nao houver take a
# decorrer, ou se a conversao falhar (o ficheiro fica na pen como
# _frag_failed.mp4, ver video_files.py).
def stop_take():
    global take_path, take_started_at, _take_ffmpeg_process, _take_video_start_time

    if take_path is None:
        return None

    finished_path = take_path
    ffmpeg_process = _take_ffmpeg_process

    # O estado do take e' limpo logo no inicio: se algum passo abaixo
    # falhar, o take nao fica "preso" como ativo (antes, um erro a meio
    # deixava take_path preenchido e todas as tentativas seguintes de
    # fechar davam "No underlying output has been opened").
    take_path = None
    take_started_at = None
    _take_ffmpeg_process = None
    _take_video_start_time = None

    # A saida do buffer circular pode ja estar fechada: o proprio
    # CircularOutput2 fecha-a quando o encoder e' parado. Nesse caso
    # continua-se na mesma, para fechar o ffmpeg e guardar o ficheiro.
    if circular_output is not None:
        try:
            circular_output.close_output()
        except RuntimeError as e:
            print("Warning: take output was already closed:", e)

    if ffmpeg_process is not None:
        _finish_ffmpeg(ffmpeg_process)

    fragment_path = video_files.get_fragment_path(finished_path)

    if not os.path.exists(fragment_path):
        raise RuntimeError(f"Take file was not written: {os.path.basename(fragment_path)}")

    final_path = video_files.remux_fragmented_video(fragment_path)

    print("Take terminado:", finished_path)
    return final_path


def is_take_active():
    return take_path is not None


# Fragmentados que estao a ser GRAVADOS agora (gravacao do header e
# take). Servem para o site nao os confundir com gravacoes
# interrompidas de uma sessao anterior.
def get_recording_fragment_paths():
    fragment_paths = []

    if video_recording_path is not None:
        fragment_paths.append(os.path.abspath(video_files.get_fragment_path(video_recording_path)))

    if take_path is not None:
        fragment_paths.append(os.path.abspath(video_files.get_fragment_path(take_path)))

    return fragment_paths


# GRAVACAO DE VIDEO (usa a stream "main", em alta resolucao)
# Grava video diretamente em .mp4, sem passar por .h264 intermedio.
# Em vez do FileOutput normal do Picamera2 (que escreveria um .mp4
# comum -- so' valido se o indice/"moov atom" for escrito no fim, e por
# isso fica ilegivel se a gravacao for interrompida a meio, testado e
# confirmado neste projeto), o encoder escreve para o stdin de um
# processo ffmpeg proprio, que remuxa em tempo real com
# "-movflags +frag_keyframe+empty_moov": o indice fica espalhado ao
# longo do ficheiro em vez de so' no fim, por isso mesmo que o processo
# seja interrompido a meio (corte de energia, kill -9), tudo o que ja'
# foi escrito ate' ai fica valido e reproduzivel -- so' se perde,
# quando muito, o ultimo fragmento incompleto.
# O ffmpeg escreve no fragmentado (<nome>_frag.mp4); quando a gravacao
# termina, stop_video_recording converte-o para o .mp4 normal final
# (ver video_files.py, que explica porque).
# output_path e' opcional -- se nao for dado, gera um nome com a hora
# atual dentro de MAIN_VIDEO_DIR (uso manual, botao generico).
def start_video_recording(output_path=None):
    global video_recording, video_recording_path, video_recording_started_at
    global _video_ffmpeg_process, _video_recording_output

    if video_recording:
        raise RuntimeError("Já está a gravar")

    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"main_video_{timestamp}.mp4"
        output_path = os.path.join(MAIN_VIDEO_DIR, filename)

    fragment_path = video_files.get_fragment_path(output_path)

    _video_ffmpeg_process = _start_fragmented_ffmpeg(fragment_path)

    _video_recording_output = FileOutput(_video_ffmpeg_process.stdin)
    _add_video_output(_video_recording_output)

    video_recording = True
    video_recording_path = output_path
    video_recording_started_at = time.time()

    print("Video recording started:", fragment_path)

    return os.path.basename(output_path)


# Cria uma copia em .mp4 (normal, sem fragmentacao) de um .h264 cru --
# usado so' pelos videos montados a partir de imagens (modo continuo e
# eventos do modo combinado, em visual/continuous_video.py), que
# continuam em .h264+remuxe por serem produzidos numa so' passagem
# ja' com as imagens todas em seguranca, sem o mesmo risco de corte a
# meio que a gravacao ao vivo tinha. fps e' o ritmo real de reproducao
# desse ficheiro (1/VIDEO_FRAME_DISPLAY_SECONDS, nesse caso) -- sem
# isto o ffmpeg assume 25fps por omissao e a duracao fica errada.
# So' copia o stream (sem recodificar), por isso e' quase instantaneo.
# Devolve o caminho do .mp4, ou None se o ffmpeg falhar.
def remux_to_mp4(h264_path, fps):
    mp4_path = os.path.splitext(h264_path)[0] + ".mp4"

    try:
        subprocess.run(
            ["ffmpeg", "-y", "-r", str(fps), "-i", h264_path, "-c", "copy", mp4_path],
            check=True, capture_output=True
        )
        return mp4_path
    except Exception as e:
        print("ERROR remuxing to mp4:", e)
        return None


# Para a gravacao e arranca, em background, a conversao do fragmentado
# para o .mp4 final. O .mp4 final so' aparece na pen quando a conversao
# termina (a notificacao "Video ready" avisa).
def stop_video_recording():
    global video_recording, video_recording_path, video_recording_started_at
    global _video_ffmpeg_process, _video_recording_output

    if not video_recording:
        raise RuntimeError("Não está a gravar")

    # Tira a saida da gravacao do encoder (o encoder continua a correr
    # se o buffer circular tambem estiver ligado) e fecha o ffmpeg.
    _remove_video_output(_video_recording_output)
    _video_recording_output = None

    _finish_ffmpeg(_video_ffmpeg_process)
    _video_ffmpeg_process = None

    fragment_path = video_files.get_fragment_path(video_recording_path)
    print("Video recording stopped, converting:", fragment_path)
    video_files.start_remux_in_background(fragment_path)

    video_recording = False
    video_recording_path = None
    video_recording_started_at = None