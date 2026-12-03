import multiprocessing
import queue

from config import ACOUSTIC_EVENT_QUEUE_MAX_SIZE, AUDIO_STREAM_QUEUE_MAX_SIZE

# Gestor partilhado entre o FastAPI e o processo unico de captura
# acustica (ver acoustic/detection_worker.py). Esse processo corre
# sempre, desde o arranque da app; classificar e gravar sao apenas
# comportamentos controlados por estas duas flags, nao processos
# separados -- assim so ha UM dono do microfone.
manager = multiprocessing.Manager()

acoustic_status = manager.dict()

# Controlado pelo main.py, lido pelo detection_worker.py a cada iteracao:
acoustic_status["detection_enabled"] = False
acoustic_status["recording_enabled"] = False
acoustic_status["recording_filename"] = None
acoustic_status["audio_stream_enabled"] = False

# Modo "Gravar Deteção Áudio": a classificacao corre na mesma, mas cada
# deteccao abre um take de audio, que comeca nos segundos guardados em
# memoria (ver ACOUSTIC_PRE_BUFFER_SECONDS). E' independente da
# recording_enabled, que e' a gravacao manual do header.
acoustic_status["take_mode_enabled"] = False

# Preenchido pelo worker enquanto um take esta a ser gravado, para o
# botao da aba mostrar o tempo do take.
acoustic_status["take_recording"] = False
acoustic_status["take_started_at"] = None

# Modo ligado na aba ("detection", "take" ou None) e a hora a que foi
# ligado, para o cronometro no botao. Escritos pelo main.py.
acoustic_status["mode"] = None
acoustic_status["mode_started_at"] = None

# Usados pelo modo combinado: abrir/fechar um take a mando do outro
# sensor, e escrever esse take na pasta do evento em vez da pasta da
# aba Audio.
acoustic_status["take_force_open"] = False
acoustic_status["take_force_close"] = False
acoustic_status["take_output_dir"] = None
acoustic_status["take_name_prefix"] = None

# Nome exato a dar ao proximo take (sem extensao). O modo combinado
# usa-o para o take de audio do evento ficar com o MESMO nome do video
# e das notas desse evento.
acoustic_status["take_force_name"] = None

# True no modo combinado: os takes so' abrem a pedido do motor dos
# eventos, nunca por uma deteccao acustica isolada.
acoustic_status["take_only_on_force"] = False

# Preenchidos pelo worker quando um take fecha, para quem o pediu saber
# que ficheiro saiu.
acoustic_status["last_take_name"] = None
acoustic_status["last_take_dir"] = None
acoustic_status["last_take_seconds"] = 0
acoustic_status["last_take_detections"] = 0

# Intervalo minimo entre classificacoes, em segundos. 1.0 = classifica
# todos os blocos de 1s, um a seguir ao outro (comportamento original).
# Um valor maior salta blocos entretanto (continuam a ser lidos, para
# a gravacao/stream nao pararem, so' nao sao classificados) -- util
# para aliviar CPU quando o resto do sistema (YOLO, camara) esta
# ocupado. O main.py aplica um minimo com base em
# classification_duration_seconds antes de aceitar um valor novo.
acoustic_status["detection_interval_seconds"] = 1.0

# Hora (time.time()) do ultimo bloco de audio lido. O sensor_monitor.py
# usa-a para saber se o microfone continua a entregar audio.
acoustic_status["microphone_last_block_time"] = None

# Preenchido pelo detection_worker.py, lido pelo main.py:
acoustic_status["latest_label"] = None
acoustic_status["latest_timestamp"] = None
acoustic_status["class_counts"] = manager.dict()

# Tempo (s) que a ultima chamada a classify_window() demorou de facto
# neste Pi -- usado pelo main.py para impedir um detection_interval_seconds
# mais curto do que o hardware consegue.
acoustic_status["classification_duration_seconds"] = None

# Historico de deteccoes de vespa (so as classificadas como asian_hornet),
# usado para a tabela na pagina web. Espelha o detection_history do visual.
acoustic_history = manager.list()
MAX_HISTORY_LENGTH = 200

# Fila de eventos "vespa detetada", consumida pelo combined_controller
# no modo combinado. Fora do modo combinado ninguem a le, por isso tem
# tamanho limitado e descarta o mais antigo quando enche.
hornet_event_queue = multiprocessing.Queue(maxsize=ACOUSTIC_EVENT_QUEUE_MAX_SIZE)

# Fila de blocos de audio (em .wav, ja prontos), consumida pelo
# endpoint /audio_feed/chunk no main.py enquanto audio_stream_enabled
# estiver ligado. Tamanho pequeno de proposito -- se o browser nao for
# a tempo de consumir, e' melhor perder blocos antigos do que acumular
# atraso (ficaria a "arrastar" cada vez mais atras do som real).
audio_stream_queue = multiprocessing.Queue(maxsize=AUDIO_STREAM_QUEUE_MAX_SIZE)


# Acrescenta uma entrada ao historico de deteccoes de vespa.
def append_history(entry):
    acoustic_history.append(entry)

    while len(acoustic_history) > MAX_HISTORY_LENGTH:
        acoustic_history.pop(0)


# Soma a nova classificacao as contagens acumuladas desde o inicio da sessao.
def update_cumulative_counts(label):
    class_counts = acoustic_status["class_counts"]

    if label in class_counts:
        class_counts[label] = class_counts[label] + 1
    else:
        class_counts[label] = 1


# Publica um evento "vespa detetada" na fila. Se a fila estiver cheia
# (ninguem a consumir, por nao estar no modo combinado), descarta o
# evento mais antigo para dar lugar ao novo.
def publish_hornet_event(event):
    try:
        hornet_event_queue.put_nowait(event)
    except queue.Full:
        try:
            hornet_event_queue.get_nowait()
        except queue.Empty:
            pass
        hornet_event_queue.put_nowait(event)


# Publica um bloco de audio (bytes de um .wav de ~1s) na fila do
# stream ao vivo. Descarta o mais antigo se a fila estiver cheia.
def publish_audio_stream_chunk(chunk_bytes):
    try:
        audio_stream_queue.put_nowait(chunk_bytes)
    except queue.Full:
        try:
            audio_stream_queue.get_nowait()
        except queue.Empty:
            pass
        audio_stream_queue.put_nowait(chunk_bytes)
