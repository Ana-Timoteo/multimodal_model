import multiprocessing
import queue
import time

from config import V_DETECTION_BUFFER_MAX_SIZE

# Fila partilhada entre o FastAPI e o processo worker do YOLO.
# Tamanho limitado: quando enche, a captura mais antiga e' descartada.
capture_queue = multiprocessing.Queue(maxsize=V_DETECTION_BUFFER_MAX_SIZE)

# Gestor partilhado para os dicionarios de estado e resultados,
# visiveis tanto no processo do FastAPI como no processo do worker.
manager = multiprocessing.Manager()
results_store = manager.dict()

# Historico de deteccoes (so as que tiveram pelo menos um decete),
# usado para a tabela na pagina web. Tamanho limitado para nao crescer
# sem fim numa sessao longa.
detection_history = manager.list()
MAX_HISTORY_LENGTH = 200

detection_status = manager.dict()
detection_status["mode"] = "idle"
detection_status["running"] = False
detection_status["pending_count"] = 0
detection_status["class_counts"] = manager.dict()
detection_status["latest_job_id"] = None


# Hora (time.time()) a que o modo continuo atual foi ligado, para o
# cronometro no botao. None quando nao ha nenhum a correr.
detection_status["started_at"] = None
detection_status["interval_seconds"] = None

# Fila de eventos "vespa detetada visualmente", consumida pelo
# combined_controller no sentido "video continuo dispara audio".
# Espelha a hornet_event_queue do lado acustico. Fora desse modo
# ninguem a le, por isso tem tamanho limitado e descarta o mais
# antigo quando enche.
visual_hornet_event_queue = multiprocessing.Queue(maxsize=50)

# Historico dos eventos do modo combinado (uma linha por evento, com
# o que cada sensor viu). Fica aqui, e nao no combined/, porque usa o
# mesmo Manager e e' escrito tanto pelo motor do combinado como pelo
# worker (quando acaba de desenhar as caixas do video do evento).
combined_history = manager.list()


def append_combined_history(entry):
    combined_history.append(entry)

    while len(combined_history) > MAX_HISTORY_LENGTH:
        combined_history.pop(0)


# Fila das deteccoes feitas ao vivo (caixas e hora da foto), publicada
# pelo worker nos modos que gravam video (continuo em video e
# combinado). E' lida no processo principal pelo visual/live_detections.py,
# que as junta ao .json do take que estiver a ser gravado. Descarta a
# mais antiga quando enche.
live_detection_queue = multiprocessing.Queue(maxsize=100)


def publish_live_detection(record):
    try:
        live_detection_queue.put_nowait(record)
    except queue.Full:
        try:
            live_detection_queue.get_nowait()
        except queue.Empty:
            pass
        live_detection_queue.put_nowait(record)


# Coloca uma nova captura na fila. Se a fila estiver cheia, descarta
# a captura mais antiga antes de colocar a nova (mantem so as recentes).
def enqueue_job(job):
    try:
        capture_queue.put_nowait(job)
    except queue.Full:
        try:
            capture_queue.get_nowait()
        except queue.Empty:
            pass
        capture_queue.put_nowait(job)

    detection_status["pending_count"] = capture_queue.qsize()


# Acrescenta uma entrada ao historico de deteccoes, e descarta a mais
# antiga se ultrapassar o tamanho maximo.
def append_history(entry):
    detection_history.append(entry)

    while len(detection_history) > MAX_HISTORY_LENGTH:
        detection_history.pop(0)


# Espera pelo resultado de um job especifico, ate um tempo limite.
# Usada no modo manual, onde a interface fica a espera do resultado.
def wait_for_result(job_id, timeout_seconds):
    start_time = time.time()

    while time.time() - start_time < timeout_seconds:
        if job_id in results_store:
            return results_store[job_id]

        time.sleep(0.2)

    raise TimeoutError("Tempo limite a espera do resultado")


# Publica um evento "vespa detetada" na fila visual. Se a fila estiver
# cheia (ninguem a consumir, por nao estar no modo combinado), descarta
# o evento mais antigo para dar lugar ao novo.
def publish_visual_hornet_event(event):
    try:
        visual_hornet_event_queue.put_nowait(event)
    except queue.Full:
        try:
            visual_hornet_event_queue.get_nowait()
        except queue.Empty:
            pass
        visual_hornet_event_queue.put_nowait(event)
