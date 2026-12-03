"""
classification/worker_jobs.py

O trabalho da classificacao manual (aba Classificacao), que corre DENTRO
do processo worker do YOLO -- e' o processo que ja tem o modelo
carregado. O worker chama process_classification_request() sempre que
nao tem capturas ao vivo a espera.

Para cada video: corre o YOLO de X em X frames (ver annotate_video.py),
grava <nome>_classificado.mp4 e <nome>_classificado.json na pasta
classification/ da pen, e mede os tempos reais para a estimativa do site.
"""

import json
import os
import queue
import time
from datetime import datetime

import event_log
from config import (
    CLASSIFICATION_DIR, PERMANENT_DATA_DIR,
    CLASSIFIED_VIDEO_SUFFIX, CLASSIFIED_NOTES_SUFFIX,
)
from classification.state import classification_queue, classification_status
from classification.annotate_video import classify_video, ClassificationCancelled


# CLASSIFICACAO MANUAL (aba Classificacao)
# Ve se ha um pedido de classificacao e, se houver, classifica os
# videos um a um. Demora minutos, mas so' e' pedida com os modos de
# deteccao desligados, por isso nao ha capturas ao vivo a espera.
def process_classification_request(model, config):
    try:
        request = classification_queue.get_nowait()
    except queue.Empty:
        return

    video_paths = request["video_paths"]
    frame_step = request["frame_step"]

    # cancel_requested nao e' limpo aqui: pode ter sido pedido antes de
    # o worker pegar no pedido (e' limpo no fim, e ao fazer o pedido).
    classification_status["running"] = True
    classification_status["started_at"] = time.time()
    classification_status["frame_step"] = frame_step
    classification_status["total_videos"] = len(video_paths)
    classification_status["done_videos"] = 0
    classification_status["last_error"] = None

    event_log.add_event(
        "classification", "info",
        f"Classification started: {len(video_paths)} video(s), every {frame_step} frames."
    )

    for video_path in video_paths:
        if classification_status["cancel_requested"]:
            break

        try:
            classify_one_video(model, config, video_path, frame_step)
        except ClassificationCancelled:
            event_log.add_event("classification", "info", "Classification cancelled.")
            break
        except Exception as e:
            classification_status["last_error"] = f"{os.path.basename(video_path)}: {e}"
            event_log.add_event(
                "classification", "error",
                f"Error classifying {os.path.basename(video_path)}: {e}"
            )

        classification_status["done_videos"] = classification_status["done_videos"] + 1

    classification_status["running"] = False
    classification_status["cancel_requested"] = False
    classification_status["current_video"] = None
    classification_status["current_frame"] = 0
    classification_status["current_total_frames"] = 0


# Classifica um video e escreve, na pasta da classificacao, o video com
# as caixas e o .json com as deteccoes e os dados da classificacao.
def classify_one_video(model, config, video_path, frame_step):
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    output_path = os.path.join(CLASSIFICATION_DIR, base_name + CLASSIFIED_VIDEO_SUFFIX)
    notes_path = os.path.join(CLASSIFICATION_DIR, base_name + CLASSIFIED_NOTES_SUFFIX)

    classification_status["current_video"] = os.path.basename(video_path)
    classification_status["current_frame"] = 0
    classification_status["current_total_frames"] = 0

    started_at = time.time()

    def on_progress(frame_index, total_frames):
        classification_status["current_frame"] = frame_index
        classification_status["current_total_frames"] = total_frames

    def should_cancel():
        return classification_status["cancel_requested"]

    summary = classify_video(
        model, config, video_path, output_path, frame_step,
        on_progress=on_progress, should_cancel=should_cancel,
    )

    duration_seconds = time.time() - started_at
    update_measured_times(summary, duration_seconds)

    notes_content = {
        # Caminho relativo a pasta de dados da pen (ex.: visual/video_detecao/x.mp4).
        "source_video": os.path.relpath(video_path, PERMANENT_DATA_DIR),
        "source_file": os.path.basename(video_path),
        "classified_video": os.path.basename(output_path),
        "classified_at": datetime.now().isoformat(timespec="seconds"),
        "frame_step": frame_step,
        "duration_seconds": round(duration_seconds, 1),
        "frames": summary["frames"],
        "fps": summary["fps"],
        "image_width": summary["image_width"],
        "image_height": summary["image_height"],
        "class_counts": count_classified_detections(summary["detections"]),
        "detections": summary["detections"],
    }

    with open(notes_path, "w", encoding="utf-8") as notes_file:
        json.dump(notes_content, notes_file, indent=2)

    event_log.add_event(
        "classification", "info",
        f"Video classified: {os.path.basename(output_path)} ({duration_seconds:.0f}s)"
    )


# Guarda os tempos medidos (media simples com o valor anterior), para a
# estimativa do site ficar cada vez mais perto do real neste Pi.
def update_measured_times(summary, duration_seconds):
    if summary["inference_count"] == 0 or summary["frames"] == 0:
        return

    seconds_per_inference = summary["inference_seconds"] / summary["inference_count"]

    # O resto do tempo (ler, desenhar e codificar) repartido por frame.
    other_seconds = max(duration_seconds - summary["inference_seconds"], 0.0)
    seconds_per_frame = other_seconds / summary["frames"]

    previous_inference = classification_status["seconds_per_inference"]
    previous_frame = classification_status["seconds_per_frame"]

    if previous_inference is not None:
        seconds_per_inference = (previous_inference + seconds_per_inference) / 2

    if previous_frame is not None:
        seconds_per_frame = (previous_frame + seconds_per_frame) / 2

    classification_status["seconds_per_inference"] = seconds_per_inference
    classification_status["seconds_per_frame"] = seconds_per_frame


# Em quantos momentos (frames analisados) cada classe foi vista. Um
# frame com duas vespas conta uma vez.
def count_classified_detections(detections):
    class_counts = {}

    for detection in detections:
        classes_in_frame = set()

        for box in detection["boxes"]:
            classes_in_frame.add(box["class_name"])

        for class_name in classes_in_frame:
            if class_name in class_counts:
                class_counts[class_name] = class_counts[class_name] + 1
            else:
                class_counts[class_name] = 1

    return class_counts
