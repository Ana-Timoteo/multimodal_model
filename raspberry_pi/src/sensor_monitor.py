"""
sensor_monitor.py

Vigia o microfone e a camara enquanto a app corre, e avisa quando um
deles deixa de funcionar (faixa vermelha e som no site, notificacao no
painel).

Microfone: o worker acustico escreve a hora de cada bloco de audio lido
(acoustic_status["microphone_last_block_time"]). Se passar
MICROPHONE_TIMEOUT_SECONDS sem blocos, ou se o worker terminar (o que
acontece quando o microfone e' desligado da USB), o microfone conta
como desligado. Enquanto estiver em falta, este modulo volta a arrancar
o worker de MICROPHONE_RETRY_SECONDS em MICROPHONE_RETRY_SECONDS
segundos; quando o microfone voltar, a deteccao e as gravacoes
continuam sozinhas.

Camara: o camera.py guarda a hora de cada frame e o brilho medio da
imagem. Conta como falha se nao houver frames durante
CAMERA_TIMEOUT_SECONDS, ou se a imagem estiver preta durante
CAMERA_DARK_SECONDS. A camara nao e' religada sozinha: e' preciso ver o
cabo e reiniciar o programa.
"""

import threading
import time

import camera
import event_log
from acoustic.detection_state import acoustic_status
from config import (
    MICROPHONE_TIMEOUT_SECONDS, MICROPHONE_RETRY_SECONDS,
    CAMERA_TIMEOUT_SECONDS, CAMERA_DARK_BRIGHTNESS, CAMERA_DARK_SECONDS,
    SENSOR_STARTUP_GRACE_SECONDS,
)

CHECK_INTERVAL_SECONDS = 2

SENSOR_NAMES = {
    "microphone": "Microphone",
    "camera": "Camera",
}

_lock = threading.Lock()
_monitor_thread = None
_running = False

# Funcoes do main.py para saber se o worker acustico esta vivo e para o
# voltar a arrancar (o main.py e' o dono do processo).
_is_acoustic_worker_alive = None
_restart_acoustic_worker = None

# Estado de cada sensor: ok, desde quando esta em falta e porque
# ("reason" e' um codigo curto que o site traduz; "message" vai para as
# notificacoes).
_sensor_status = {
    "microphone": {"ok": True, "since": None, "reason": None, "message": ""},
    "camera": {"ok": True, "since": None, "reason": None, "message": ""},
}

_started_at = None
_microphone_grace_until = 0.0
_last_microphone_retry = 0.0
_camera_dark_since = None


# Arranca a vigilancia. is_worker_alive() devolve True se o worker
# acustico estiver a correr; restart_worker() mata-o (se ainda existir)
# e arranca outro.
def start(is_worker_alive, restart_worker):
    global _monitor_thread, _running, _started_at
    global _is_acoustic_worker_alive, _restart_acoustic_worker, _microphone_grace_until

    if _monitor_thread is not None:
        return

    _is_acoustic_worker_alive = is_worker_alive
    _restart_acoustic_worker = restart_worker
    _started_at = time.time()
    _microphone_grace_until = _started_at + SENSOR_STARTUP_GRACE_SECONDS

    _running = True
    _monitor_thread = threading.Thread(target=_monitor_loop, daemon=True)
    _monitor_thread.start()


# Para a vigilancia (chamada ao desligar a app, antes de parar os
# workers, para nao voltar a arrancar o worker acustico nesse momento).
def stop():
    global _running, _monitor_thread

    _running = False

    if _monitor_thread is not None:
        _monitor_thread.join(timeout=CHECK_INTERVAL_SECONDS + 3)
        _monitor_thread = None


# Estado dos sensores para o /state (o site mostra a faixa vermelha).
def get_status():
    with _lock:
        status = {}

        for sensor_name in _sensor_status:
            sensor = _sensor_status[sensor_name]
            status[sensor_name] = {
                "ok": sensor["ok"],
                "since": sensor["since"],
                "reason": sensor["reason"],
                "message": sensor["message"],
            }

    return status


def _monitor_loop():
    while _running:
        try:
            _check_microphone()
            _check_camera()
        except Exception as e:
            print("Warning: sensor monitor error:", e)

        time.sleep(CHECK_INTERVAL_SECONDS)


def _format_duration(seconds):
    minutes = int(seconds // 60)
    remaining_seconds = int(seconds % 60)
    return f"{minutes:02d}:{remaining_seconds:02d}"


# Muda o estado de um sensor e deixa uma notificacao so' quando o estado
# muda (nao a cada verificacao).
def _set_sensor_state(sensor_name, is_ok, reason, message):
    with _lock:
        sensor = _sensor_status[sensor_name]
        was_ok = sensor["ok"]

        if is_ok:
            offline_since = sensor["since"]
            sensor["ok"] = True
            sensor["since"] = None
            sensor["reason"] = None
            sensor["message"] = ""
        else:
            sensor["reason"] = reason
            sensor["message"] = message

            if was_ok:
                sensor["ok"] = False
                sensor["since"] = time.time()

    display_name = SENSOR_NAMES[sensor_name]

    if was_ok and not is_ok:
        event_log.add_event("system", "error", f"{display_name} failure: {message}")

    elif not was_ok and is_ok:
        offline_seconds = time.time() - offline_since
        event_log.add_event(
            "system", "info",
            f"{display_name} is back (was offline for {_format_duration(offline_seconds)})."
        )


# MICROFONE
def _check_microphone():
    global _last_microphone_retry, _microphone_grace_until

    now = time.time()

    # Logo depois do arranque (ou de religar) o worker ainda esta a
    # carregar o modelo e a abrir o microfone.
    if now < _microphone_grace_until:
        return

    worker_alive = _is_acoustic_worker_alive()
    last_block_time = acoustic_status["microphone_last_block_time"]

    if not worker_alive:
        is_ok = False
        reason = "disconnected"
        message = "microphone disconnected or not found"
    elif last_block_time is None or now - last_block_time > MICROPHONE_TIMEOUT_SECONDS:
        is_ok = False
        reason = "no_audio"
        message = "no audio from the microphone"
    else:
        is_ok = True
        reason = None
        message = ""

    _set_sensor_state("microphone", is_ok, reason, message)

    if is_ok:
        return

    # Volta a tentar abrir o microfone: arranca um worker novo. Se o
    # microfone ainda nao estiver ligado, o worker termina logo e
    # tenta-se outra vez daqui a MICROPHONE_RETRY_SECONDS.
    if now - _last_microphone_retry < MICROPHONE_RETRY_SECONDS:
        return

    _last_microphone_retry = now
    print("Trying to reopen the microphone...")

    try:
        _restart_acoustic_worker()
    except Exception as e:
        print("Warning: could not restart acoustic worker:", e)
        return

    # Da tempo ao worker novo para abrir o microfone antes de voltar a
    # verificar. Nao usa a espera toda do arranque: se o microfone
    # ainda nao existir, o worker termina em poucos segundos.
    _microphone_grace_until = time.time() + MICROPHONE_RETRY_SECONDS


# CAMARA
def _check_camera():
    global _camera_dark_since

    now = time.time()

    if now - _started_at < SENSOR_STARTUP_GRACE_SECONDS:
        return

    camera_health = camera.get_camera_health()
    last_frame_time = camera_health["last_frame_time"]
    brightness = camera_health["brightness"]

    if last_frame_time is None or now - last_frame_time > CAMERA_TIMEOUT_SECONDS:
        _camera_dark_since = None
        _set_sensor_state(
            "camera", False, "no_frames",
            "no images from the camera (check the cable and restart the program)"
        )
        return

    if brightness is not None and brightness < CAMERA_DARK_BRIGHTNESS:
        if _camera_dark_since is None:
            _camera_dark_since = now

        if now - _camera_dark_since >= CAMERA_DARK_SECONDS:
            _set_sensor_state(
                "camera", False, "dark",
                "camera image is black (check the cable, or it is night)"
            )

        return

    _camera_dark_since = None
    _set_sensor_state("camera", True, None, "")
