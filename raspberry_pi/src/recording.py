"""
recording.py

Gravacoes manuais do header: Gravar Video, Gravar Audio e Gravar
Combinado. As tres bloqueiam-se entre si: so' pode estar uma ativa de
cada vez, e quem tenta ligar outra recebe um erro (o site mostra os
outros dois botoes desativados enquanto uma esta ligada).

Este modulo e' o unico dono do estado destas gravacoes (tipo ativo e
hora de inicio), de onde o /state tira o que os botoes mostram.
Nenhuma delas interfere com o stream nem com os modos de deteccao.

O .wav do Gravar Audio e do Gravar Combinado leva no fim o nome do
microfone (MAIN_MICROPHONE_NAME). Com a caixa "+ 2.º microfone" marcada,
o 2.o microfone grava ao mesmo tempo para outro .wav com o mesmo nome e
o nome dele no fim (ver second_microphone.py). O .mp4 nao leva nome de
microfone.
"""

import os
import threading
import time
from datetime import datetime

import camera
import combined as combined_controller
import event_log
import second_microphone
from acoustic.detection_state import acoustic_status
from config import (
    MAIN_AUDIO_DIR, MAIN_COMBINED_DIR, MAIN_MICROPHONE_NAME, SECOND_MICROPHONE_NAME,
)

RECORDING_TYPES = ("video", "audio", "combined")

# Garante que dois pedidos ao mesmo tempo (por ex. dois browsers) nao
# ligam duas gravacoes.
_recording_lock = threading.Lock()

_active_type = None
_started_at = None
_file_names = []

# True enquanto o 2.o microfone esta a gravar com a gravacao ativa.
_second_microphone_active = False


# Devolve o estado atual das gravacoes do header.
def get_recording_state():
    recording_state = {
        "type": _active_type,
        "started_at": _started_at,
        "files": list(_file_names),
        "second_microphone": _second_microphone_active,
    }
    return recording_state


# Nome do .wav de um microfone: <nome da gravacao>_<microfone>.wav.
def get_audio_filename(recording_name, microphone_name):
    cleaned_name = second_microphone.clean_microphone_name(microphone_name)
    return f"{recording_name}_{cleaned_name}.wav"


# Liga o 2.o microfone para a gravacao recording_name, na pasta
# folder_path. Se nao conseguir, deixa um aviso e a gravacao normal
# continua. Devolve o nome do ficheiro, ou None.
def _start_second_microphone(folder_path, recording_name):
    audio_filename = get_audio_filename(recording_name, SECOND_MICROPHONE_NAME)
    audio_path = os.path.join(folder_path, audio_filename)

    try:
        second_microphone.start(audio_path)
        return audio_filename

    except Exception as e:
        event_log.add_event(
            "recording", "error",
            f"Second microphone not recording ({e}). Main recording continues."
        )
        return None


# Liga a gravacao do tipo pedido ("video", "audio" ou "combined").
# use_second_microphone so' conta no audio e no combinado. Devolve a
# lista de nomes dos ficheiros criados. Lanca RuntimeError com uma
# mensagem clara se nao for possivel ligar.
def start_recording(recording_type, use_second_microphone=False):
    global _active_type, _started_at, _file_names, _second_microphone_active

    if recording_type not in RECORDING_TYPES:
        raise RuntimeError(f"Unknown recording type: {recording_type}")

    with _recording_lock:
        if _active_type is not None:
            raise RuntimeError(f"A {_active_type} recording is already active.")

        # Enquanto o audio dos eventos do modo combinado usar a mesma
        # gravacao do worker acustico, nao podemos mexer nela a meio de
        # um evento (o ficheiro do evento ficaria cortado). Temporario:
        # deixa de ser preciso quando o audio passar a ter um buffer com
        # varios consumidores (passos 4 e 5).
        microphone_busy = acoustic_status["recording_enabled"]

        second_microphone_filename = None

        if recording_type == "video":
            file_names = [camera.start_video_recording()]

        elif recording_type == "audio":
            if microphone_busy:
                raise RuntimeError("Microphone is busy recording a combined-mode event.")

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            recording_name = f"main_audio_{timestamp}"
            audio_filename = get_audio_filename(recording_name, MAIN_MICROPHONE_NAME)
            audio_path = os.path.join(MAIN_AUDIO_DIR, audio_filename)

            acoustic_status["recording_filename"] = audio_path
            acoustic_status["recording_enabled"] = True

            file_names = [audio_filename]

            if use_second_microphone:
                second_microphone_filename = _start_second_microphone(MAIN_AUDIO_DIR, recording_name)

        else:
            if microphone_busy:
                raise RuntimeError("Microphone is busy recording a combined-mode event.")

            main_audio_suffix = second_microphone.clean_microphone_name(MAIN_MICROPHONE_NAME)
            video_filename, audio_filename = combined_controller.start_manual_recording(main_audio_suffix)
            file_names = [video_filename, audio_filename]

            if use_second_microphone:
                # O .mp4 chama-se <nome da gravacao>.mp4.
                recording_name = os.path.splitext(video_filename)[0]
                second_microphone_filename = _start_second_microphone(MAIN_COMBINED_DIR, recording_name)

        if second_microphone_filename is not None:
            file_names.append(second_microphone_filename)

        _active_type = recording_type
        _started_at = time.time()
        _file_names = file_names
        _second_microphone_active = second_microphone_filename is not None

    event_log.add_event(
        "recording", "info",
        f"Recording started ({recording_type}): " + ", ".join(file_names)
    )
    return file_names


# Para a gravacao ativa, seja ela qual for. Lanca RuntimeError se nao
# houver nenhuma.
def stop_recording():
    global _active_type, _started_at, _file_names, _second_microphone_active

    with _recording_lock:
        if _active_type is None:
            raise RuntimeError("No recording is active.")

        stopped_type = _active_type
        duration_seconds = time.time() - _started_at

        if stopped_type == "video":
            camera.stop_video_recording()
        elif stopped_type == "audio":
            acoustic_status["recording_enabled"] = False
        else:
            combined_controller.stop_manual_recording()

        second_microphone_warning = None

        if _second_microphone_active:
            second_microphone_warning = second_microphone.stop()

        _active_type = None
        _started_at = None
        _file_names = []
        _second_microphone_active = False

    if second_microphone_warning is not None:
        event_log.add_event("recording", "error", second_microphone_warning)

    minutes = int(duration_seconds // 60)
    seconds = int(duration_seconds % 60)

    event_log.add_event(
        "recording", "info",
        f"Recording stopped ({stopped_type}) after {minutes:02d}:{seconds:02d}."
    )
