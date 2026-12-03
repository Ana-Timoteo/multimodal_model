"""
visual/take_controller.py

Modo "Deteção Contínua Vídeo" da aba Visual.

Enquanto esta ligado, o encoder da camara grava sempre para um buffer
circular em RAM (camera.start_circular_buffer), e o agendador continua
a tirar fotos a taxa escolhida para o YOLO as analisar. Nada vai para
a pen enquanto nao houver deteccao.

Quando o worker deteta uma vespa, publica um evento; esta thread
apanha-o e abre um take. Como o take comeca com o que esta no buffer,
o ficheiro cobre tambem os segundos ANTES da deteccao -- que e' o que
compensa o atraso do YOLO (ver get_pre_buffer_seconds no config).

O take dura TAKE_DURATION_SECONDS a contar da deteccao. Se houver nova
deteccao nos ultimos TAKE_EXTEND_WINDOW_SECONDS, e' estendido outra
vez, ate TAKE_MAX_DURATION_SECONDS -- senao uma vespa que fique por
perto ficava partida em takes separados, com um buraco no meio.

O take e' gravado diretamente na pen, com o video ORIGINAL (sem caixas).
Enquanto grava fica em .mp4 fragmentado: se a app ou o Pi forem abaixo
a meio, o que ja foi gravado fica na pen (aparece como "interrompido"
na aba Classificacao, com um botao para o converter).

As deteccoes feitas ao vivo durante o take (hora da foto e caixas) vao
para <nome>_detecoes.json, ao lado do video (ver visual/live_detections.py).
O site desenha essas caixas por cima do video; nao ha pos-processamento
automatico. A classificacao completa (YOLO de X em X frames) faz-se a
pedido, na aba Classificacao.
"""

import os
import queue
import threading
import time
from datetime import datetime

import camera
import event_log
from config import (
    TAKE_DURATION_SECONDS, TAKE_EXTEND_WINDOW_SECONDS, TAKE_MAX_DURATION_SECONDS,
    VISUAL_VIDEO_DETECAO_DIR, get_pre_buffer_seconds,
)
from visual import live_detections
from visual.detection_state import visual_hornet_event_queue, append_history

_monitor_thread = None
_stop_flag = threading.Event()

# Hora (time.time()) a que o take atual deve fechar, e a hora a que
# abriu. Zero quando nao ha take a decorrer.
_take_deadline = 0.0
_take_opened_at = 0.0
_take_name = None


# Liga o modo: buffer circular a correr e thread a vigiar as deteccoes.
def start(detection_interval_seconds):
    global _monitor_thread

    pre_buffer_seconds = get_pre_buffer_seconds(detection_interval_seconds)
    camera.start_circular_buffer(pre_buffer_seconds)

    # Deita fora eventos antigos, para uma deteccao de ha' dez minutos
    # nao abrir um take agora.
    _drain_event_queue()

    _stop_flag.clear()

    _monitor_thread = threading.Thread(target=_monitor_loop, daemon=True)
    _monitor_thread.start()

    event_log.add_event(
        "visual", "info",
        f"Continuous video mode on (pre-buffer {pre_buffer_seconds:.0f}s)."
    )


# Desliga o modo. Um take a decorrer e' fechado e vai na mesma para
# pos-processamento.
def stop():
    _stop_flag.set()

    if _monitor_thread is not None:
        _monitor_thread.join(timeout=5)

    if camera.is_take_active():
        _close_take()

    camera.stop_circular_buffer()

    event_log.add_event("visual", "info", "Continuous video mode off.")


def is_active():
    return not _stop_flag.is_set() and _monitor_thread is not None and _monitor_thread.is_alive()


# Estado do take atual, para a pagina mostrar o tempo a contar no botao.
def get_take_state():
    if not camera.is_take_active():
        return {"recording": False, "seconds": 0}

    return {
        "recording": True,
        "seconds": time.time() - _take_opened_at,
    }


def _drain_event_queue():
    while True:
        try:
            visual_hornet_event_queue.get_nowait()
        except queue.Empty:
            return


# Ciclo da thread: espera por eventos de deteccao e fecha o take quando
# chega a hora.
def _monitor_loop():
    while not _stop_flag.is_set():
        try:
            event = visual_hornet_event_queue.get(timeout=1)
        except queue.Empty:
            event = None

        if event is not None:
            _handle_hornet_event(event)

        if camera.is_take_active() and time.time() >= _take_deadline:
            _close_take()


def _handle_hornet_event(event):
    global _take_deadline

    if not camera.is_take_active():
        _open_take()
        return

    time_left = _take_deadline - time.time()

    if time_left > TAKE_EXTEND_WINDOW_SECONDS:
        return

    # Nova deteccao perto do fim: estende, sem passar do maximo.
    latest_possible_end = _take_opened_at + TAKE_MAX_DURATION_SECONDS
    _take_deadline = min(time.time() + TAKE_DURATION_SECONDS, latest_possible_end)

    event_log.add_event("visual", "info", "Take extended (new detection).")


def _open_take():
    global _take_deadline, _take_opened_at, _take_name

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _take_name = f"visual_video_detecao_{timestamp}"

    # O video original vai diretamente para a pen.
    video_path = os.path.join(VISUAL_VIDEO_DETECAO_DIR, _take_name + ".mp4")

    try:
        camera.start_take(video_path)
    except Exception as e:
        event_log.add_event("visual", "error", f"Could not start take: {e}")
        _take_name = None
        return

    live_detections.begin_take(video_path, camera.get_take_video_start_time())

    _take_opened_at = time.time()
    _take_deadline = _take_opened_at + TAKE_DURATION_SECONDS

    event_log.add_event("visual", "detection", "Hornet detected — recording take.")


def _close_take():
    global _take_deadline, _take_opened_at, _take_name

    take_opened_at = _take_opened_at
    duration_seconds = time.time() - _take_opened_at

    _take_deadline = 0.0
    _take_opened_at = 0.0
    _take_name = None

    video_path = None

    try:
        video_path = camera.stop_take()
    except Exception as e:
        event_log.add_event("visual", "error", f"Could not close take: {e}")

    # Fecha sempre as deteccoes ao vivo do take (sem video, nao escreve).
    notes_file, class_counts = live_detections.end_take(video_path)

    if video_path is None:
        return

    history_entry = {
        "timestamp": datetime.fromtimestamp(take_opened_at).isoformat(timespec="seconds"),
        "mode": "continuous_video",
        "detections": class_counts,
        "file": "video_detecao/" + os.path.basename(video_path),
        "notes_file": None,
        "duration_seconds": round(duration_seconds, 1),
    }

    if notes_file is not None:
        history_entry["notes_file"] = "video_detecao/" + notes_file

    append_history(history_entry)

    event_log.add_event(
        "visual", "info",
        f"Take saved ({duration_seconds:.0f}s): {os.path.basename(video_path)}"
    )
