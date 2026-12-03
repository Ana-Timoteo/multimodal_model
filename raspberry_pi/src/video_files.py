"""
video_files.py

Conversao (remux) dos videos gravados em .mp4 fragmentado para .mp4
normal.

Enquanto grava, o video fica em .mp4 fragmentado (<nome>_frag.mp4):
se a app for abaixo a meio, tudo o que ja foi escrito continua valido.
O preco e' o cabecalho do ficheiro ficar com a tabela de frames vazia,
e varios leitores (o Filmes e TV do Windows, alguns browsers) mostram
entao um fps e uma duracao sem sentido.

Por isso, quando a gravacao termina, o fragmentado e' convertido para
.mp4 normal (<nome>.mp4) com "-c copy" (sem recodificar, sem perda de
qualidade) e "+faststart" (cabecalho no inicio do ficheiro, para o
browser comecar a reproduzir logo). O fragmentado so' e' apagado
depois de a conversao terminar com sucesso.

Os fragmentados que sobram de uma sessao interrompida (a app ou o Pi
foram abaixo a meio) NAO sao convertidos automaticamente no arranque:
ficam na pen como gravacoes "interrompidas" (abrem no VLC) e so' sao
convertidos se se pedir no site (botao "Converter").

As conversoes a correr nesta sessao ficam registadas em memoria
(get_active_conversions): o site mostra o aviso "nao desligar" enquanto
houver alguma, e o botao fisico so' espera por estas -- nunca por
fragmentos antigos parados.

Tem tambem read_video_info(), que le as dimensoes, o fps e o numero de
frames de um video (usado pelas deteccoes ao vivo e pela classificacao).
"""

import os
import subprocess
import threading

import cv2

import event_log
from config import FRAGMENTED_VIDEO_SUFFIX, FAILED_FRAGMENTED_VIDEO_SUFFIX, CAMERA_FPS

# Sufixo do ficheiro temporario onde o ffmpeg escreve durante a
# conversao. So' passa a ter o nome final quando o ffmpeg termina bem,
# para nunca existir um <nome>.mp4 meio escrito.
REMUX_TEMPORARY_SUFFIX = "_remux.mp4"

# Tempo maximo de uma conversao. Com "-c copy" um take de 3 minutos
# converte-se em segundos; isto so' evita que um ficheiro estragado
# deixe uma conversao (e o aviso "nao desligar") pendurada para sempre.
REMUX_TIMEOUT_SECONDS = 600

# Fragmentados que estao a ser convertidos neste momento (caminhos).
# Serve para distinguir uma conversao a decorrer de um fragmentado
# antigo parado na pen (de uma gravacao interrompida).
_converting_paths = set()
_converting_lock = threading.Lock()


def _mark_converting(fragment_path):
    with _converting_lock:
        _converting_paths.add(os.path.abspath(fragment_path))


def _unmark_converting(fragment_path):
    with _converting_lock:
        _converting_paths.discard(os.path.abspath(fragment_path))


# True se este fragmentado esta a ser convertido agora.
def is_converting(fragment_path):
    with _converting_lock:
        return os.path.abspath(fragment_path) in _converting_paths


# Nomes finais (<nome>.mp4) dos videos que estao a ser convertidos
# agora, para o aviso do site e para o botao fisico.
def get_active_conversions():
    with _converting_lock:
        fragment_paths = sorted(_converting_paths)

    video_names = []

    for fragment_path in fragment_paths:
        video_names.append(os.path.basename(get_final_path(fragment_path)))

    return video_names


# Devolve o caminho do fragmentado correspondente a um caminho final.
# Exemplo: main_video_20260922_103512.mp4 -> main_video_20260922_103512_frag.mp4
def get_fragment_path(final_path):
    base_path, _extension = os.path.splitext(final_path)
    fragment_path = base_path + FRAGMENTED_VIDEO_SUFFIX
    return fragment_path


# Devolve o caminho final correspondente a um fragmentado (o inverso de
# get_fragment_path).
def get_final_path(fragment_path):
    base_path = fragment_path[:-len(FRAGMENTED_VIDEO_SUFFIX)]
    final_path = base_path + ".mp4"
    return final_path


# Converte um fragmentado para .mp4 normal. Devolve o caminho final, ou
# None se falhar (incluindo passar de REMUX_TIMEOUT_SECONDS).
def remux_fragmented_video(fragment_path):
    _mark_converting(fragment_path)

    try:
        return _remux_fragmented_video(fragment_path)
    finally:
        _unmark_converting(fragment_path)


def _remux_fragmented_video(fragment_path):
    final_path = get_final_path(fragment_path)
    base_path = fragment_path[:-len(FRAGMENTED_VIDEO_SUFFIX)]
    temporary_path = base_path + REMUX_TEMPORARY_SUFFIX
    final_filename = os.path.basename(final_path)

    ffmpeg_command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", fragment_path,
        "-c", "copy",
        "-movflags", "+faststart",
        temporary_path,
    ]

    try:
        completed_process = subprocess.run(
            ffmpeg_command, capture_output=True, text=True, timeout=REMUX_TIMEOUT_SECONDS
        )
        return_code = completed_process.returncode
        error_output = completed_process.stderr
    except subprocess.TimeoutExpired:
        return_code = -1
        error_output = f"ffmpeg did not finish in {REMUX_TIMEOUT_SECONDS}s"

    if return_code != 0:
        # O ffmpeg escreve varias linhas de erro; a ultima e' a que
        # resume o problema, e e' a unica que cabe bem no painel.
        error_lines = error_output.strip().splitlines()
        error_text = "unknown ffmpeg error"

        if len(error_lines) > 0:
            error_text = error_lines[-1]

        if os.path.exists(temporary_path):
            os.remove(temporary_path)

        # Muda o nome do fragmentado, para ficar marcado como falhado
        # (e nao voltar a aparecer como "interrompido" com o botao
        # Converter). O ficheiro fica na pen (pode ainda abrir no VLC).
        failed_path = base_path + FAILED_FRAGMENTED_VIDEO_SUFFIX
        os.replace(fragment_path, failed_path)

        event_log.add_event(
            "recording", "error",
            f"Could not convert {final_filename} (kept as {os.path.basename(failed_path)}): {error_text}"
        )
        return None

    # A ordem importa: primeiro o nome final, so' depois apagar o
    # fragmentado. Se a app for abaixo entre os dois passos, fica o .mp4
    # final e o fragmentado aparece como "interrompido" (converter outra
    # vez so' substitui o .mp4 por outro igual).
    os.replace(temporary_path, final_path)
    os.remove(fragment_path)

    event_log.add_event("recording", "info", f"Video ready: {final_filename}")

    return final_path


# Converte um fragmentado numa thread em background, para a rota que
# parou a gravacao responder logo ao browser. Avisa no painel que ha um
# video a ser processado e que o programa nao deve ser desligado.
def start_remux_in_background(fragment_path):
    # Marca ja aqui (e nao so' dentro da thread), para quem perguntar
    # logo a seguir ja a ver como "a converter".
    _mark_converting(fragment_path)

    final_filename = os.path.basename(get_final_path(fragment_path))
    event_log.add_event(
        "recording", "info",
        f"Converting {final_filename} — do not turn off the program until it is ready."
    )

    remux_thread = threading.Thread(
        target=remux_fragmented_video,
        args=(fragment_path,),
        daemon=True,
    )
    remux_thread.start()


# Converte, a pedido do site, um fragmentado que sobrou de uma sessao
# interrompida. Lanca RuntimeError com uma mensagem clara se nao puder.
def convert_interrupted_video(fragment_path):
    if not fragment_path.endswith(FRAGMENTED_VIDEO_SUFFIX):
        raise RuntimeError("Este ficheiro não é uma gravação interrompida.")

    if not os.path.isfile(fragment_path):
        raise RuntimeError("Ficheiro não encontrado na pen.")

    if is_converting(fragment_path):
        raise RuntimeError("Este vídeo já está a ser convertido.")

    start_remux_in_background(fragment_path)


# Le as dimensoes, o fps e o numero de frames de um video.
def read_video_info(video_path):
    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    capture.release()

    if fps is None or fps <= 0:
        fps = CAMERA_FPS

    video_info = {
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": max(frame_count, 0),
    }
    return video_info
