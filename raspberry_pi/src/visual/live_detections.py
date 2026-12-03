"""
visual/live_detections.py

Deteccoes feitas AO VIVO durante um take de video (aba Visual e eventos
do modo combinado).

O worker do YOLO publica cada deteccao (hora da foto e caixas) na
live_detection_queue. Uma thread deste modulo, no processo principal,
vai lendo essa fila e:
- guarda em memoria as deteccoes dos ultimos LIVE_DETECTIONS_MEMORY_SECONDS
  segundos, porque o video do take comeca no buffer circular, ANTES do
  disparo -- a deteccao que abriu o take ja aconteceu quando ele abre;
- junta ao take atual as que caem dentro dele.

Quando o take fecha, escreve <nome>_detecoes.json ao lado do video, com
o segundo do video de cada deteccao. O site usa este ficheiro para
desenhar as caixas por cima do video original, que nunca e' alterado.

So' ha um take de video de cada vez (a camara so' tem um), por isso so'
ha um "take atual".
"""

import json
import os
import queue
import threading
import time
from collections import deque
from datetime import datetime

from config import (
    LIVE_BOX_DISPLAY_SECONDS, LIVE_DETECTIONS_MEMORY_SECONDS, LIVE_DETECTIONS_SUFFIX,
)
from video_files import read_video_info
from visual.detection_state import live_detection_queue

_lock = threading.Lock()
_reader_thread = None

# Deteccoes recentes: (hora em segundos, registo do worker).
_recent_detections = deque()

# Take atual: caminho do video, hora de inicio do video e deteccoes.
# None quando nao ha take a gravar.
_current_take = None


# Arranca a thread que le a fila do worker. Chamada uma vez, no
# arranque da app.
def start():
    global _reader_thread

    if _reader_thread is not None:
        return

    _reader_thread = threading.Thread(target=_reader_loop, daemon=True)
    _reader_thread.start()


def _reader_loop():
    while True:
        try:
            record = live_detection_queue.get(timeout=1)
        except queue.Empty:
            continue
        except (EOFError, OSError):
            # A fila deixa de existir quando a app esta a fechar.
            return

        _add_record(record)


# Converte a hora ISO do worker ("2026-09-27T12:51:24.123456") em
# segundos, na mesma escala que time.time().
def _record_time(record):
    return datetime.fromisoformat(record["timestamp"]).timestamp()


def _add_record(record):
    record_time = _record_time(record)

    with _lock:
        _recent_detections.append((record_time, record))

        # Esquece as que ja nao podem cair em nenhum take.
        oldest_allowed = time.time() - LIVE_DETECTIONS_MEMORY_SECONDS

        while len(_recent_detections) > 0 and _recent_detections[0][0] < oldest_allowed:
            _recent_detections.popleft()

        if _current_take is not None and record_time >= _current_take["video_start_time"]:
            _current_take["records"].append((record_time, record))


# Chamada logo a seguir a abrir um take de video. video_start_time e' a
# hora (time.time()) a que o video comeca, ja contando com o buffer
# circular (ver camera.get_take_video_start_time).
def begin_take(video_path, video_start_time):
    global _current_take

    with _lock:
        records = []

        # As deteccoes de antes da abertura que ja estao no video.
        for record_time, record in _recent_detections:
            if record_time >= video_start_time:
                records.append((record_time, record))

        _current_take = {
            "video_path": video_path,
            "video_start_time": video_start_time,
            "records": records,
        }


# Chamada quando o take fecha. final_video_path e' o .mp4 final (pode
# ser None se a conversao falhou; nesse caso nao se escreve nada).
# Devolve (nome do .json, contagens por classe), ou (None, {}).
def end_take(final_video_path):
    global _current_take

    # Da uma ultima oportunidade as deteccoes que ja estavam na fila.
    _drain_queue_now()

    with _lock:
        take = _current_take
        _current_take = None

    if take is None or final_video_path is None:
        return None, {}

    # O fim do video e' contado pela duracao real do ficheiro: o buffer
    # circular escreve com um atraso igual a sua duracao, por isso o
    # video nao chega ate ao instante em que o take fechou.
    video_end_time = time.time()

    try:
        video_info = read_video_info(final_video_path)

        if video_info["fps"] > 0 and video_info["frame_count"] > 0:
            video_duration = video_info["frame_count"] / video_info["fps"]
            video_end_time = take["video_start_time"] + video_duration
    except Exception as e:
        print("Warning: could not read take duration:", e)

    detections = []

    # Por ordem de hora (a fila pode trazer alguma fora de ordem).
    sorted_records = sorted(take["records"], key=lambda item: item[0])

    for record_time, record in sorted_records:
        if record_time > video_end_time:
            continue

        detections.append({
            "second": round(record_time - take["video_start_time"], 2),
            "timestamp": record["timestamp"],
            "boxes": record["boxes"],
        })

    image_width = None
    image_height = None

    if len(take["records"]) > 0:
        first_record = take["records"][0][1]
        image_width = first_record["image_width"]
        image_height = first_record["image_height"]

    base_path = os.path.splitext(final_video_path)[0]
    notes_path = base_path + LIVE_DETECTIONS_SUFFIX

    notes_content = {
        "video": os.path.basename(final_video_path),
        "video_start_time": datetime.fromtimestamp(take["video_start_time"]).isoformat(timespec="milliseconds"),
        # O inicio do video so' e' conhecido com esta margem: o take
        # comeca no primeiro keyframe do buffer (um por segundo).
        "video_start_accuracy_seconds": 1,
        "box_display_seconds": LIVE_BOX_DISPLAY_SECONDS,
        "image_width": image_width,
        "image_height": image_height,
        "detections": detections,
    }

    with open(notes_path, "w", encoding="utf-8") as notes_file:
        json.dump(notes_content, notes_file, indent=2)

    class_counts = count_live_detections(detections)

    return os.path.basename(notes_path), class_counts


def _drain_queue_now():
    while True:
        try:
            record = live_detection_queue.get_nowait()
        except (queue.Empty, EOFError, OSError):
            return

        _add_record(record)


# Em quantas fotos analisadas cada classe foi vista. Uma foto com duas
# vespas conta uma vez.
def count_live_detections(detections):
    class_counts = {}

    for detection in detections:
        classes_in_photo = set()

        for box in detection["boxes"]:
            classes_in_photo.add(box["class_name"])

        for class_name in classes_in_photo:
            if class_name in class_counts:
                class_counts[class_name] = class_counts[class_name] + 1
            else:
                class_counts[class_name] = 1

    return class_counts
