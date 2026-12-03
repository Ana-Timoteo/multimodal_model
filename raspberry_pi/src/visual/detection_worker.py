import os
import queue
import shutil

import event_log
from config import (
    ANNOTATED_DIR, VISUAL_PHOTO_DETECAO_DIR,
    VISUAL_HORNET_CLASS_NAME,
)
from visual.detection_state import (
    capture_queue, results_store, detection_status, append_history,
    publish_visual_hornet_event, publish_live_detection,
)
from visual.detection import load_detection_config, load_model, run_detection
from classification.worker_jobs import process_classification_request

# Modos em que as deteccoes ao vivo vao para o .json do take de video.
LIVE_DETECTION_MODES = ("continuous_video", "combined")


# Funcao principal do processo worker. Carrega o modelo uma unica vez,
# e depois fica em ciclo a espera de novas capturas na fila. Assim que
# acaba de processar uma imagem, vai logo buscar a proxima.
def run_worker():
    config = load_detection_config()
    model = load_model(config)

    print("YOLO worker ready, waiting for captures...")

    while True:
        # A deteccao ao vivo tem prioridade: so' quando nao ha capturas
        # a espera e' que se ve se ha uma classificacao pedida (e o site
        # so' a deixa pedir com os modos de deteccao desligados).
        try:
            job = capture_queue.get(timeout=1)
        except queue.Empty:
            process_classification_request(model, config)
            continue

        handle_capture_job(model, config, job)


# Corre o YOLO numa captura, guarda o que interessa e avisa quem estiver
# a espera (historico, modo combinado, modo continuo em video).
def handle_capture_job(model, config, job):
    print("Processing job:", job["id"])

    try:
        detection_summary = run_detection(
            model,
            job["path"],
            ANNOTATED_DIR,
            config["conf_threshold"],
            config["class_names"]
        )

        detection_summary["job_id"] = job["id"]
        detection_summary["timestamp"] = job["timestamp"]

        # No modo continuo em video as imagens nao interessam (o
        # que fica e' o take), por isso sao sempre descartadas.
        keep_images = job.get("keep_images", True)
        has_detection = detection_summary["total_detections"] > 0

        if keep_images and (has_detection or job.get("keep_always", False)):
            move_to_permanent_storage(job["path"], detection_summary["annotated_filename"])
        else:
            discard_temporary_files(job["path"], detection_summary["annotated_filename"])

        results_store[job["id"]] = detection_summary
        update_cumulative_counts(detection_summary["detections"])
        detection_status["latest_job_id"] = job["id"]

        if has_detection and keep_images:
            history_entry = {
                "timestamp": job["timestamp"],
                "mode": job.get("mode", "single"),
                "detections": detection_summary["detections"],
                "file": "photo_detecao/" + detection_summary["annotated_filename"],
                "notes_file": None,
            }
            append_history(history_entry)

        # Nos modos que gravam video, as caixas vao para o .json do take
        # (a hora e' a da foto, nao a do fim da inferencia).
        if has_detection and job.get("mode") in LIVE_DETECTION_MODES:
            live_record = {
                "timestamp": job["timestamp"],
                "boxes": detection_summary["boxes"],
                "image_width": detection_summary["image_width"],
                "image_height": detection_summary["image_height"],
            }
            publish_live_detection(live_record)

        if has_detection:
            event_log.add_event(
                "visual", "detection",
                "Detected: " + describe_detections(detection_summary["detections"])
            )

        if detection_summary["detections"].get(VISUAL_HORNET_CLASS_NAME, 0) > 0:
            target_confidences = detection_summary["confidences"].get(VISUAL_HORNET_CLASS_NAME, [])
            max_confidence_pct = max(target_confidences) * 100 if target_confidences else None

            hornet_event = {
                "timestamp": job["timestamp"],
                "job_id": job["id"],
                "confidence_pct": max_confidence_pct,
            }
            publish_visual_hornet_event(hornet_event)

    except Exception as e:
        event_log.add_event("visual", "error", f"Error processing image: {e}")

    detection_status["pending_count"] = capture_queue.qsize()


# Texto curto com as classes detetadas, para a notificacao.
def describe_detections(class_counts):
    parts = []

    for class_name in class_counts:
        parts.append(f"{class_counts[class_name]}x {class_name}")

    return ", ".join(parts)


# Apaga a foto original (ja nao se guarda "raw" nenhum) e move a
# imagem anotada da pasta temporaria para a pen, agora que a deteccao
# terminou com sucesso.
def move_to_permanent_storage(raw_path, annotated_filename):
    if os.path.exists(raw_path):
        os.remove(raw_path)

    annotated_source = os.path.join(ANNOTATED_DIR, annotated_filename)
    annotated_destination = os.path.join(VISUAL_PHOTO_DETECAO_DIR, annotated_filename)
    shutil.move(annotated_source, annotated_destination)


# Apaga a imagem original e a anotada das pastas temporarias, quando
# nao houve nenhuma deteccao -- nao vale a pena gastar espaco na pen
# com imagens vazias.
def discard_temporary_files(raw_path, annotated_filename):
    if os.path.exists(raw_path):
        os.remove(raw_path)

    annotated_path = os.path.join(ANNOTATED_DIR, annotated_filename)
    if os.path.exists(annotated_path):
        os.remove(annotated_path)


# Soma as novas decetes as contagens acumuladas desde o inicio da sessao.
def update_cumulative_counts(new_counts):
    class_counts = detection_status["class_counts"]

    for class_name in new_counts:
        if class_name in class_counts:
            class_counts[class_name] = class_counts[class_name] + new_counts[class_name]
        else:
            class_counts[class_name] = new_counts[class_name]
