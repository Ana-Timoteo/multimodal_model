"""
visual/classification.py

Aba Classificacao (processo principal): lista os videos originais que
estao na pen, recebe os pedidos de classificacao e monta o historico
das classificacoes ja feitas.

O trabalho em si (YOLO de X em X frames e o video com as caixas) corre
no worker do YOLO -- ver process_classification_request em
visual/detection_worker.py. Aqui so' se valida o pedido e se poe na
classification_queue.

Os videos e o historico sao lidos da pen, e nao de listas em memoria:
assim nada se perde quando a app reinicia.
"""

import json
import os
import queue
from datetime import datetime

from config import (
    PERMANENT_DATA_DIR, CLASSIFICATION_DIR, CLASSIFICATION_SOURCE_DIRS,
    CLASSIFIED_VIDEO_SUFFIX, CLASSIFIED_NOTES_SUFFIX, LIVE_DETECTIONS_SUFFIX,
    FRAGMENTED_VIDEO_SUFFIX, FAILED_FRAGMENTED_VIDEO_SUFFIX,
    ANNOTATE_FRAME_STEP, CLASSIFICATION_SECONDS_PER_INFERENCE,
    CLASSIFICATION_SECONDS_PER_FRAME,
)
import camera
import video_files
from visual.annotate_video import read_video_info
from visual.detection_state import classification_queue, classification_status

# Ficheiros .mp4 que nao sao videos originais.
EXCLUDED_VIDEO_SUFFIXES = (
    FRAGMENTED_VIDEO_SUFFIX,
    FAILED_FRAGMENTED_VIDEO_SUFFIX,
    "_remux.mp4",
    CLASSIFIED_VIDEO_SUFFIX,
)

# Passo maximo aceite (frames). Acima disto quase nao ha inferencias.
MAX_FRAME_STEP = 1000

# Informacao de cada video (frames, fps, duracao), guardada para nao
# abrir o video a cada atualizacao da pagina. Chave: caminho; valor:
# (data de alteracao, tamanho, informacao).
_video_info_cache = {}

# O mesmo para o historico: conteudo de cada .json de classificacao.
_history_cache = {}


# Caminho relativo a pasta de dados da pen, sempre com "/", que e' o
# que o site usa (ex.: "visual/video_detecao/visual_video_detecao_x.mp4").
def get_video_id(video_path):
    relative_path = os.path.relpath(video_path, PERMANENT_DATA_DIR)
    return relative_path.replace(os.sep, "/")


# Caminho completo de um id vindo do site. Devolve None se o id nao for
# de um video original que esteja nas pastas conhecidas.
def get_video_path(video_id):
    for folder_path in CLASSIFICATION_SOURCE_DIRS.values():
        for file_name in _list_original_videos(folder_path):
            video_path = os.path.join(folder_path, file_name)

            if get_video_id(video_path) == video_id:
                return video_path

    return None


def _list_original_videos(folder_path):
    video_names = []

    if not os.path.isdir(folder_path):
        return video_names

    for file_name in os.listdir(folder_path):
        if not file_name.endswith(".mp4"):
            continue

        if file_name.endswith(EXCLUDED_VIDEO_SUFFIXES):
            continue

        video_names.append(file_name)

    return video_names


# Le a hora do proprio nome do ficheiro (..._20260927_125124.mp4). Se o
# nome nao tiver esse formato, usa a data de alteracao do ficheiro.
def _get_video_time(file_name, video_path):
    base_name = os.path.splitext(file_name)[0]
    name_parts = base_name.split("_")

    if len(name_parts) >= 2:
        timestamp_text = name_parts[-2] + "_" + name_parts[-1]

        try:
            return datetime.strptime(timestamp_text, "%Y%m%d_%H%M%S")
        except ValueError:
            pass

    return datetime.fromtimestamp(os.path.getmtime(video_path))


def _get_cached_video_info(video_path):
    file_stat = os.stat(video_path)
    cache_key = (file_stat.st_mtime, file_stat.st_size)

    cached = _video_info_cache.get(video_path)

    if cached is not None and cached[0] == cache_key:
        return cached[1]

    try:
        video_info = read_video_info(video_path)
    except Exception as e:
        print("Warning: could not read video info:", video_path, e)
        video_info = {"width": 0, "height": 0, "fps": 0, "frame_count": 0}

    _video_info_cache[video_path] = (cache_key, video_info)
    return video_info


# Lista todos os videos originais da pen, do mais recente para o mais
# antigo, com o que o site precisa para os mostrar e estimar o tempo.
def list_videos():
    videos = []

    for source_name, folder_path in CLASSIFICATION_SOURCE_DIRS.items():
        for file_name in _list_original_videos(folder_path):
            video_path = os.path.join(folder_path, file_name)
            video_info = _get_cached_video_info(video_path)

            base_name = os.path.splitext(file_name)[0]
            live_notes_path = os.path.join(folder_path, base_name + LIVE_DETECTIONS_SUFFIX)
            classified_path = os.path.join(CLASSIFICATION_DIR, base_name + CLASSIFIED_VIDEO_SUFFIX)

            duration_seconds = 0

            if video_info["fps"] > 0:
                duration_seconds = video_info["frame_count"] / video_info["fps"]

            live_notes_id = None

            if os.path.exists(live_notes_path):
                live_notes_id = get_video_id(live_notes_path)

            videos.append({
                "id": get_video_id(video_path),
                "source": source_name,
                "name": file_name,
                "timestamp": _get_video_time(file_name, video_path).isoformat(timespec="seconds"),
                "size_bytes": os.path.getsize(video_path),
                "frames": video_info["frame_count"],
                "fps": video_info["fps"],
                "duration_seconds": round(duration_seconds, 1),
                "live_notes": live_notes_id,
                "classified": os.path.exists(classified_path),
                "status": "ready",
            })

        # Takes e gravacoes que ficaram em fragmentado (sessao
        # interrompida): aparecem na lista para se poderem converter,
        # mas so' se classificam depois de convertidos.
        videos.extend(_list_unfinished_videos(source_name, folder_path))

    videos.sort(key=lambda video: video["timestamp"], reverse=True)
    return videos


# Fragmentados de uma pasta que nao estao a ser gravados agora: ou a
# converter, ou interrompidos (sobraram de uma sessao anterior).
def _list_unfinished_videos(source_name, folder_path):
    unfinished = []

    if not os.path.isdir(folder_path):
        return unfinished

    recording_fragments = camera.get_recording_fragment_paths()

    for file_name in os.listdir(folder_path):
        if not file_name.endswith(FRAGMENTED_VIDEO_SUFFIX):
            continue

        fragment_path = os.path.join(folder_path, file_name)

        if os.path.abspath(fragment_path) in recording_fragments:
            continue

        if video_files.is_converting(fragment_path):
            status = "converting"
        else:
            status = "interrupted"

        final_name = os.path.basename(video_files.get_final_path(fragment_path))

        unfinished.append({
            "id": get_video_id(fragment_path),
            "source": source_name,
            "name": final_name,
            "timestamp": _get_video_time(final_name, fragment_path).isoformat(timespec="seconds"),
            "size_bytes": os.path.getsize(fragment_path),
            "frames": 0,
            "fps": 0,
            "duration_seconds": 0,
            "live_notes": None,
            "classified": False,
            "status": status,
        })

    return unfinished


# Historico das classificacoes, montado a partir dos .json que estao na
# pasta da classificacao, da mais recente para a mais antiga.
def list_history():
    history = []

    if not os.path.isdir(CLASSIFICATION_DIR):
        return history

    for file_name in os.listdir(CLASSIFICATION_DIR):
        if not file_name.endswith(CLASSIFIED_NOTES_SUFFIX):
            continue

        notes_path = os.path.join(CLASSIFICATION_DIR, file_name)
        notes_content = _read_cached_notes(notes_path)

        if notes_content is None:
            continue

        video_name = notes_content.get("classified_video")
        video_id = None

        if video_name and os.path.exists(os.path.join(CLASSIFICATION_DIR, video_name)):
            video_id = get_video_id(os.path.join(CLASSIFICATION_DIR, video_name))

        history.append({
            "classified_at": notes_content.get("classified_at", ""),
            "source_video": notes_content.get("source_video"),
            "source_file": notes_content.get("source_file"),
            "frame_step": notes_content.get("frame_step"),
            "duration_seconds": notes_content.get("duration_seconds"),
            "class_counts": notes_content.get("class_counts", {}),
            "video": video_id,
            "notes": get_video_id(notes_path),
        })

    history.sort(key=lambda entry: entry["classified_at"], reverse=True)
    return history


def _read_cached_notes(notes_path):
    modified_time = os.path.getmtime(notes_path)
    cached = _history_cache.get(notes_path)

    if cached is not None and cached[0] == modified_time:
        return cached[1]

    try:
        with open(notes_path, "r", encoding="utf-8") as notes_file:
            notes_content = json.load(notes_file)
    except Exception as e:
        print("Warning: could not read classification notes:", notes_path, e)
        return None

    _history_cache[notes_path] = (modified_time, notes_content)
    return notes_content


# Tempos usados na estimativa: os medidos neste Pi, se ja houver, senao
# os valores iniciais do config.
def get_timing():
    seconds_per_inference = classification_status["seconds_per_inference"]
    seconds_per_frame = classification_status["seconds_per_frame"]

    if seconds_per_inference is None:
        seconds_per_inference = CLASSIFICATION_SECONDS_PER_INFERENCE

    if seconds_per_frame is None:
        seconds_per_frame = CLASSIFICATION_SECONDS_PER_FRAME

    timing = {
        "seconds_per_inference": seconds_per_inference,
        "seconds_per_frame": seconds_per_frame,
        "measured": classification_status["seconds_per_inference"] is not None,
    }
    return timing


def get_status():
    status = {
        "running": classification_status["running"],
        "cancel_requested": classification_status["cancel_requested"],
        "started_at": classification_status["started_at"],
        "frame_step": classification_status["frame_step"],
        "total_videos": classification_status["total_videos"],
        "done_videos": classification_status["done_videos"],
        "current_video": classification_status["current_video"],
        "current_frame": classification_status["current_frame"],
        "current_total_frames": classification_status["current_total_frames"],
        "last_error": classification_status["last_error"],
        "default_frame_step": ANNOTATE_FRAME_STEP,
        "timing": get_timing(),
    }
    return status


def is_running():
    return classification_status["running"]


# Poe um pedido de classificacao na fila do worker. Lanca RuntimeError
# com uma mensagem clara se o pedido nao for valido.
def start(video_ids, frame_step):
    if classification_status["running"]:
        raise RuntimeError("Já há uma classificação a correr.")

    if frame_step < 1 or frame_step > MAX_FRAME_STEP:
        raise RuntimeError(f"O passo tem de estar entre 1 e {MAX_FRAME_STEP} frames.")

    if len(video_ids) == 0:
        raise RuntimeError("Escolhe pelo menos um vídeo.")

    video_paths = []

    for video_id in video_ids:
        video_path = get_video_path(video_id)

        if video_path is None:
            raise RuntimeError(f"Vídeo não encontrado na pen: {video_id}")

        video_paths.append(video_path)

    request = {
        "video_paths": video_paths,
        "frame_step": frame_step,
    }

    # Marca ja como a correr, para um segundo clique nao fazer outro
    # pedido antes de o worker pegar neste.
    classification_status["running"] = True
    classification_status["cancel_requested"] = False
    classification_status["total_videos"] = len(video_paths)
    classification_status["done_videos"] = 0
    classification_status["frame_step"] = frame_step

    try:
        classification_queue.put_nowait(request)
    except queue.Full:
        classification_status["running"] = False
        raise RuntimeError("Já há um pedido de classificação à espera.")


# Pede ao worker para parar. O video a meio e' apagado; os que ja
# estavam classificados ficam.
def cancel():
    if not classification_status["running"]:
        return False

    classification_status["cancel_requested"] = True
    return True
