"""
combined/event_engine.py

Modo combinado: validação cruzada entre os dois sensores.

Quatro modos, nunca mais do que um ligado:

  acoustic         Áudio contínuo. Quando deteta, liga a câmara durante
                   a janela de confirmação e vê se o YOLO também deteta.
  visual           Vídeo contínuo. Quando o YOLO deteta, liga a escuta
                   durante a janela e vê se o áudio também deteta.
  acoustic_record  Como o "acoustic", mas grava os dois takes do evento
                   (áudio e vídeo), a começar no instante do disparo.
  visual_record    Como o "visual", com os mesmos dois takes.

O sensor principal é o que dispara; o outro só trabalha durante a
janela de confirmação -- é isso que evita ter os dois a gastar CPU o
tempo todo. Se o segundo sensor confirmar dentro da janela, o evento
fica CONFIRMADO; senão fica FALSO POSITIVO, e a linha do histórico diz
qual dos dois viu o quê.

Os takes reaproveitam o que já existe: o buffer circular da aba Visual
(camera.py) e o gravador com buffer da aba Áudio (acoustic/audio_takes.py).
Por isso os ficheiros do evento também apanham os segundos ANTES do
disparo.

Ficam sempre os ficheiros ORIGINAIS: o vídeo sem caixas, com as
deteções feitas ao vivo em <evento>_detecoes.json (o site desenha as
caixas por cima do vídeo a partir dele, ver visual/live_detections.py),
e o áudio com as deteções acústicas em <evento>.json. A classificação
completa do vídeo faz-se a pedido, na aba Classificação.
"""

import os
import queue
import threading
import time
from datetime import datetime

import camera
import event_log
from acoustic.detection_state import acoustic_status, hornet_event_queue
from config import (
    ACOUSTIC_CONFIRMATION_WINDOW_SECONDS, COMBINED_EVENTO_ACUSTICO_DIR,
    COMBINED_EVENTO_VISUAL_DIR,
    TAKE_DURATION_SECONDS, TAKE_EXTEND_WINDOW_SECONDS, TAKE_MAX_DURATION_SECONDS,
    get_pre_buffer_seconds,
)
from visual import detection_scheduler as visual_scheduler
from visual import live_detections
from visual.detection_state import (
    visual_hornet_event_queue, combined_history, append_combined_history,
)

COMBINED_MODES = ("acoustic", "visual", "acoustic_record", "visual_record")

# Modos em que o sensor principal e' o audio.
ACOUSTIC_FIRST_MODES = ("acoustic", "acoustic_record")

# Modos que gravam os dois takes do evento.
RECORDING_MODES = ("acoustic_record", "visual_record")

_engine_thread = None
_stop_flag = threading.Event()

_mode = None
_started_at = None
_image_interval_seconds = 5
_audio_interval_seconds = 1

# Estado do evento em curso, mostrado nos quadradinhos dos botoes.
_event_state = {
    "in_window": False,
    "acoustic_detected": False,
    "visual_detected": False,
}


def is_active():
    return _mode is not None


def get_mode():
    return _mode


# Resumo para a pagina: modo ligado, ha quanto tempo, e o que cada
# sensor ja detetou no evento em curso.
def get_summary():
    return {
        "mode": _mode,
        "started_at": _started_at,
        "image_interval_seconds": _image_interval_seconds,
        "audio_interval_seconds": _audio_interval_seconds,
        "event": dict(_event_state),
    }


def get_history():
    history_list = list(combined_history)
    history_list.reverse()
    return history_list


# Liga um dos quatro modos.
def start(mode, image_interval_seconds, audio_interval_seconds):
    global _engine_thread, _mode, _started_at
    global _image_interval_seconds, _audio_interval_seconds

    if mode not in COMBINED_MODES:
        raise RuntimeError(f"Unknown combined mode: {mode}")

    if _mode is not None:
        raise RuntimeError("A combined mode is already running.")

    _image_interval_seconds = image_interval_seconds
    _audio_interval_seconds = audio_interval_seconds

    _drain_queues()
    _reset_event_state()

    acoustic_status["detection_interval_seconds"] = audio_interval_seconds

    if mode in RECORDING_MODES:
        # O buffer circular tem de estar a correr antes do disparo: e'
        # dele que vem o video de antes da deteccao.
        camera.start_circular_buffer(get_pre_buffer_seconds(image_interval_seconds))
        acoustic_status["take_mode_enabled"] = True
        acoustic_status["take_only_on_force"] = True
        acoustic_status["take_output_dir"] = _get_event_dir(mode)
        acoustic_status["take_name_prefix"] = _get_event_prefix(mode)

    # O sensor principal fica a trabalhar; o outro so' na janela.
    if mode in ACOUSTIC_FIRST_MODES:
        acoustic_status["detection_enabled"] = True
    else:
        visual_scheduler.start_continuous(
            image_interval_seconds, keep_images=False, mode="combined"
        )

    _mode = mode
    _started_at = time.time()

    _stop_flag.clear()
    _engine_thread = threading.Thread(target=_engine_loop, daemon=True)
    _engine_thread.start()

    event_log.add_event("combined", "info", f"Combined mode on ({mode}).")


# Desliga o modo que estiver ligado.
def stop():
    global _mode, _started_at

    if _mode is None:
        return

    stopped_mode = _mode

    _stop_flag.set()

    if _engine_thread is not None:
        _engine_thread.join(timeout=10)

    # Um erro ao fechar os takes nao pode impedir o modo de desligar
    # (senao o modo ficava ligado para sempre e cada "parar" falhava).
    try:
        _close_event_takes(stopped_mode)
    except Exception as e:
        event_log.add_event("combined", "error", f"Error closing event takes while stopping: {e}")

    acoustic_status["detection_enabled"] = False
    acoustic_status["take_mode_enabled"] = False
    acoustic_status["take_only_on_force"] = False
    acoustic_status["take_output_dir"] = None
    acoustic_status["take_name_prefix"] = None

    visual_scheduler.stop_scheduler()

    if stopped_mode in RECORDING_MODES:
        camera.stop_circular_buffer()

    _mode = None
    _started_at = None
    _reset_event_state()

    event_log.add_event("combined", "info", f"Combined mode off ({stopped_mode}).")


def _get_event_dir(mode):
    if mode in ACOUSTIC_FIRST_MODES:
        return COMBINED_EVENTO_ACUSTICO_DIR

    return COMBINED_EVENTO_VISUAL_DIR


def _get_event_prefix(mode):
    if mode in ACOUSTIC_FIRST_MODES:
        return "combined_evento_acustico"

    return "combined_evento_visual"


def _reset_event_state():
    _event_state["in_window"] = False
    _event_state["acoustic_detected"] = False
    _event_state["visual_detected"] = False


def _drain_queues():
    for event_queue in (hornet_event_queue, visual_hornet_event_queue):
        while True:
            try:
                event_queue.get_nowait()
            except queue.Empty:
                break


# Ciclo principal: espera por um disparo do sensor principal e trata do
# evento inteiro antes de voltar a esperar.
def _engine_loop():
    if _mode in ACOUSTIC_FIRST_MODES:
        primary_queue = hornet_event_queue
    else:
        primary_queue = visual_hornet_event_queue

    while not _stop_flag.is_set():
        try:
            trigger_event = primary_queue.get(timeout=1)
        except queue.Empty:
            continue

        try:
            _handle_event(trigger_event)
        except Exception as e:
            event_log.add_event("combined", "error", f"Error handling event: {e}")


def _handle_event(trigger_event):
    mode = _mode
    acoustic_first = mode in ACOUSTIC_FIRST_MODES
    is_recording = mode in RECORDING_MODES

    _reset_event_state()
    _event_state["in_window"] = True
    _event_state["acoustic_detected"] = acoustic_first
    _event_state["visual_detected"] = not acoustic_first

    event_log.add_event(
        "combined", "detection",
        "Trigger from " + ("audio" if acoustic_first else "video") + " — checking the other sensor."
    )

    event_name = _get_event_prefix(mode) + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")

    if is_recording:
        _open_event_takes(mode, event_name)

    # Liga o segundo sensor so' durante a janela.
    if acoustic_first:
        visual_scheduler.start_continuous(
            _image_interval_seconds, keep_images=False, mode="combined"
        )
        confirmation_queue = visual_hornet_event_queue
    else:
        acoustic_status["detection_enabled"] = True
        confirmation_queue = hornet_event_queue

    if acoustic_first:
        primary_queue = hornet_event_queue
    else:
        primary_queue = visual_hornet_event_queue

    confirmed = _wait_event_window(confirmation_queue, primary_queue, is_recording)

    if acoustic_first:
        visual_scheduler.stop_scheduler()
    else:
        acoustic_status["detection_enabled"] = False

    video_file = None
    audio_file = None
    notes_file = None

    if is_recording:
        video_file, audio_file, notes_file = _close_event_takes(mode, event_name)

    _append_event_history(mode, event_name, confirmed, video_file, audio_file, notes_file)

    _event_state["in_window"] = False


# Espera pelo fim do evento e diz se o segundo sensor confirmou.
#
# A espera nao acaba assim que a confirmacao chega: o evento so' fecha
# quando a janela de confirmacao termina E o take ja tem a sua duracao
# (nos modos que gravam). Assim os quadradinhos dos botoes mostram a
# janela inteira e os ficheiros do evento nao ficam cortados.
#
# Enquanto espera, uma nova deteccao do sensor principal perto do fim
# estende o evento, tal como nos takes das outras abas.
def _wait_event_window(confirmation_queue, primary_queue, is_recording):
    started_at = time.time()
    window_end = started_at + ACOUSTIC_CONFIRMATION_WINDOW_SECONDS

    if is_recording:
        deadline = max(window_end, started_at + TAKE_DURATION_SECONDS)
    else:
        deadline = window_end

    latest_possible_end = started_at + TAKE_MAX_DURATION_SECONDS
    confirmed = False

    while time.time() < deadline and not _stop_flag.is_set():
        # O segundo sensor: basta uma deteccao para confirmar, mas
        # continua-se a espera ate ao fim.
        if not confirmed:
            try:
                confirmation_queue.get(timeout=0.5)
                confirmed = True

                if _mode in ACOUSTIC_FIRST_MODES:
                    _event_state["visual_detected"] = True
                else:
                    _event_state["acoustic_detected"] = True

                continue
            except queue.Empty:
                pass
        else:
            time.sleep(0.5)

        # O sensor principal: uma deteccao nova perto do fim estende o
        # evento (so' faz diferenca nos modos que gravam).
        try:
            primary_queue.get_nowait()

            if is_recording and deadline - time.time() <= TAKE_EXTEND_WINDOW_SECONDS:
                deadline = min(time.time() + TAKE_DURATION_SECONDS, latest_possible_end)
                event_log.add_event("combined", "info", "Event extended (new detection).")
        except queue.Empty:
            pass

    return confirmed


# Abre os dois takes do evento: o de video a partir do buffer circular,
# e o de audio a partir do buffer do worker acustico.
def _open_event_takes(mode, event_name):
    # O video original vai diretamente para a pasta do evento, na pen.
    video_path = os.path.join(_get_event_dir(mode), event_name + ".mp4")

    try:
        camera.start_take(video_path)
        live_detections.begin_take(video_path, camera.get_take_video_start_time())
    except Exception as e:
        event_log.add_event("combined", "error", f"Could not start event video: {e}")

    # O take de audio fica com o mesmo nome do video e das notas.
    acoustic_status["take_force_name"] = event_name
    acoustic_status["take_force_open"] = True


# Fecha os dois takes e escreve o .json das deteccoes visuais ao vivo.
# Devolve os nomes dos ficheiros finais (video, audio, notas do video).
def _close_event_takes(mode, event_name=None):
    if mode not in RECORDING_MODES:
        return None, None, None

    video_file = None
    audio_file = None
    notes_file = None

    if camera.is_take_active():
        video_path = None

        try:
            video_path = camera.stop_take()
        except Exception as e:
            event_log.add_event("combined", "error", f"Could not close event video: {e}")

        # Fecha sempre as deteccoes ao vivo do take (sem video, nao escreve).
        live_notes_file, _class_counts = live_detections.end_take(video_path)

        if video_path is not None:
            video_file = os.path.basename(video_path)
            notes_file = live_notes_file

    # Fecha o take de audio e espera que o worker o feche de facto (so'
    # fecha quando le o bloco de 1 segundo seguinte).
    acoustic_status["take_force_close"] = True

    # Sem evento (a parar o modo) nao ha nome por que esperar: o worker
    # fecha o take e guarda-o na mesma.
    if event_name is None:
        return video_file, None, notes_file

    audio_file = _wait_for_audio_take(event_name)

    return video_file, audio_file, notes_file


def _wait_for_audio_take(event_name):
    deadline = time.time() + 5

    while time.time() < deadline:
        if acoustic_status["last_take_name"] == event_name:
            acoustic_status["last_take_name"] = None
            return event_name + ".wav"

        time.sleep(0.5)

    event_log.add_event("combined", "error", f"Event audio take did not close in time ({event_name}).")
    return None


def _append_event_history(mode, event_name, confirmed, video_file, audio_file, notes_file):
    acoustic_first = mode in ACOUSTIC_FIRST_MODES

    audio_notes_file = None

    if audio_file is not None:
        audio_notes_file = event_name + ".json"

    history_entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "name": event_name,
        "acoustic_confirmed": True if acoustic_first else confirmed,
        "visual_confirmed": confirmed if acoustic_first else True,
        "result": "confirmed" if confirmed else "false_positive",
        "folder": os.path.basename(_get_event_dir(mode)),
        "video_file": video_file,
        "audio_file": audio_file,
        "notes_file": notes_file,
        "audio_notes_file": audio_notes_file,
    }
    append_combined_history(history_entry)

    if confirmed:
        event_log.add_event("combined", "detection", f"Event confirmed by both sensors ({event_name}).")
    else:
        event_log.add_event("combined", "info", f"Event not confirmed ({event_name}).")
