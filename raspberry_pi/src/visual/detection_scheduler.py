import os
import threading
import time

from datetime import datetime

import camera

from visual.detection_state import enqueue_job, detection_status
from config import CAPTURE_DIR

scheduler_thread = None
stop_flag = threading.Event()

# Job ids capturados na sessao atual -- preenchidos por scheduler_loop
# quando corre com track_session=True. Uma lista para o modo continuo
# (usada para montar o video da sessao ao parar, e consultada a meio
# pelo modo combinado Direcao 2) e outra para a rajada (consultada
# pelo modo combinado Direcao 1, depois da rajada terminar).
_continuous_job_ids = []
_burst_job_ids = []

# Prazo (timestamp) ate ao qual create_job() forca keep_always=True,
# mesmo em chamadas que por omissao nao guardariam sem deteccao.
# Usado pelo modo combinado Direcao 2: quando um evento visual dispara,
# forca-se a guardar os proximos segundos do modo continuo (que ja
# estava a correr, com keep_always=False), sem mexer no resto da
# sessao continua.
_force_keep_deadline = 0.0


# Liga o "forcar guardar" ate ao instante dado (time.time() + segundos).
def force_keep_until(deadline_timestamp):
    global _force_keep_deadline
    _force_keep_deadline = deadline_timestamp


def _is_force_keep_active():
    return time.time() < _force_keep_deadline


# Tira uma foto e coloca-a na fila de deteccao. Devolve o id do job.
# keep_always=True marca o job para ser sempre guardado na pen, mesmo
# sem deteccao. Tambem fica marcado assim se o "forcar guardar" (ver
# force_keep_until) estiver ativo no momento, independentemente do
# valor do parametro.
def create_job(keep_always=False, keep_images=True, mode="single"):
    filename = camera.capture_photo()
    timestamp = datetime.now()
    job_id = timestamp.strftime("%Y%m%d_%H%M%S_%f")

    job = {
        "id": job_id,
        "path": os.path.join(CAPTURE_DIR, filename),
        "timestamp": timestamp.isoformat(),
        "keep_always": keep_always or _is_force_keep_active(),
        # keep_images=False: as imagens sao so' para detetar, nao ficam
        # guardadas nem entram no historico (modo continuo em video).
        "keep_images": keep_images,
        "mode": mode,
    }

    enqueue_job(job)
    return job_id


# Ciclo interno da thread, usado tanto no modo continuo como na rajada.
# duration_seconds a None significa que corre sem fim definido.
# session_list, se dado, recebe cada job_id capturado (para quem
# arrancou a sessao poder saber depois quais imagens foram tiradas).
def scheduler_loop(interval_seconds, duration_seconds, session_list=None, keep_always=False,
                   keep_images=True, mode="continuous_image"):
    start_time = time.time()

    while not stop_flag.is_set():
        job_id = create_job(keep_always=keep_always, keep_images=keep_images, mode=mode)

        if session_list is not None:
            session_list.append(job_id)

        if duration_seconds is not None:
            elapsed_time = time.time() - start_time
            if elapsed_time >= duration_seconds:
                break

        stop_flag.wait(interval_seconds)

    detection_status["running"] = False
    detection_status["mode"] = "idle"
    detection_status["started_at"] = None


# Arranca o modo continuo: uma captura a cada interval_seconds, sem fim
# definido. keep_always=False por omissao (aba Visual: so' guarda o que
# for detetado). O modo combinado Direcao 2 usa keep_always=False
# tambem, mas forca guardar temporariamente durante uma janela de
# confirmacao com force_keep_until(), sem alterar o resto da sessao.
def start_continuous(interval_seconds, keep_always=False, keep_images=True,
                     mode="continuous_image"):
    global scheduler_thread, _continuous_job_ids

    stop_flag.clear()
    _continuous_job_ids = []

    detection_status["mode"] = mode
    detection_status["running"] = True
    detection_status["interval_seconds"] = interval_seconds
    detection_status["started_at"] = time.time()

    scheduler_thread = threading.Thread(
        target=scheduler_loop,
        args=(interval_seconds, None, _continuous_job_ids, keep_always, keep_images, mode),
        daemon=True
    )
    scheduler_thread.start()


# Arranca o modo rajada: uma captura a cada interval_seconds, durante
# duration_seconds. Ja nao tem rota/botao proprio na pagina -- so' e'
# usado internamente pelo modo combinado (Direcao 1, para a janela de
# confirmacao visual, com keep_always=True -- quer o video todo, com e
# sem deteccao).
def start_burst(interval_seconds, duration_seconds, keep_always=False):
    global scheduler_thread, _burst_job_ids

    stop_flag.clear()
    _burst_job_ids = []

    detection_status["mode"] = "burst"
    detection_status["running"] = True

    scheduler_thread = threading.Thread(
        target=scheduler_loop,
        args=(interval_seconds, duration_seconds, _burst_job_ids, keep_always, True, "burst"),
        daemon=True
    )
    scheduler_thread.start()


# Devolve os job_ids capturados na ultima rajada (so' faz sentido
# chamar depois da rajada ja ter terminado).
def get_last_burst_job_ids():
    return list(_burst_job_ids)


# Devolve os job_ids capturados no modo continuo ate agora (a sessao
# pode ainda estar a correr) -- usado pelo modo combinado Direcao 2
# para saber que imagens foram tiradas dentro de uma janela.
def get_continuous_job_ids():
    return list(_continuous_job_ids)


# Para o agendador, tanto no modo continuo como na rajada.
def stop_scheduler():
    stop_flag.set()

    if scheduler_thread is not None:
        scheduler_thread.join(timeout=5)
