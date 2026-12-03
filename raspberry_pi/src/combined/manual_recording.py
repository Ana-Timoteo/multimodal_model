"""
combined/manual_recording.py

Gravacao manual conjunta de audio+video, independente das duas
direcoes do modo combinado. Usada pelo botao "Vi uma vespa" no topo
da pagina.
"""

import os
from datetime import datetime

import camera
from acoustic.detection_state import acoustic_status
from config import MAIN_COMBINED_DIR

_active = False


def is_manual_recording_active():
    return _active


# Liga a gravacao manual conjunta, com nomes de ficheiro
# correspondentes (mesma hora), para poderes correlacionar as duas
# partes mais tarde. microphone_name vai no fim do nome do .wav
# (main_combined_<hora>_<microfone>.wav); o .mp4 fica sem ele.
def start_manual_recording(microphone_name):
    global _active

    if _active:
        return None, None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = os.path.join(MAIN_COMBINED_DIR, f"main_combined_{timestamp}.mp4")
    audio_path = os.path.join(MAIN_COMBINED_DIR, f"main_combined_{timestamp}_{microphone_name}.wav")

    camera.start_video_recording(video_path)

    acoustic_status["recording_filename"] = audio_path
    acoustic_status["recording_enabled"] = True

    _active = True

    return os.path.basename(video_path), os.path.basename(audio_path)


def stop_manual_recording():
    global _active

    if not _active:
        return

    try:
        camera.stop_video_recording()
    except RuntimeError as e:
        print("WARNING: could not stop manual video recording:", e)

    acoustic_status["recording_enabled"] = False
    _active = False
