"""
classification/annotate_video.py

Classificacao manual de um video (aba Classificacao): corre o YOLO de N
em N frames do video original e escreve uma copia com as caixas
desenhadas, mais um ficheiro .json com os segundos em que houve
deteccao.

Porque de N em N frames: o YOLO leva ~3s por imagem no Pi 4. Correr em
todos os frames de um take de 60s (900 frames) demoraria perto de uma
hora. De 20 em 20 frames (~1,3s a 15 fps) sao ~45 inferencias, cerca de
2 a 3 minutos, e a caixa encontrada fica desenhada ate ao resultado
seguinte.

Corre dentro do processo worker do YOLO, que ja tem o modelo carregado,
e so' quando os modos de deteccao estao desligados (o site nao deixa
arrancar a classificacao de outra forma). O video original nunca e'
alterado.
"""

import os
import subprocess
import time

import cv2

from config import VIDEO_BITRATE
from video_files import read_video_info

# Cor e espessura das caixas (BGR, como o OpenCV espera).
BOX_COLOR = (0, 255, 0)
BOX_THICKNESS = 2


# Erro lancado quando a classificacao e' cancelada a meio (pelo site).
class ClassificationCancelled(Exception):
    pass


# Corre o modelo num frame e devolve as caixas acima do limiar, ja em
# valores simples (o resultado do YOLO nao passa entre funcoes de forma
# comoda).
def detect_boxes(model, frame, conf_threshold, class_names):
    results = model(frame, verbose=False)[0]
    boxes = []

    for box in results.boxes:
        confidence = float(box.conf[0])

        if confidence < conf_threshold:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        class_id = int(box.cls[0])

        boxes.append({
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
            "class_name": class_names[class_id],
            "confidence": round(confidence, 3),
        })

    return boxes


def draw_boxes(frame, boxes):
    for box in boxes:
        label = f"{box['class_name']} {box['confidence']:.2f}"

        cv2.rectangle(frame, (box["x1"], box["y1"]), (box["x2"], box["y2"]), BOX_COLOR, BOX_THICKNESS)
        cv2.putText(
            frame, label, (box["x1"], max(box["y1"] - 10, 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, BOX_COLOR, 2
        )


# Arranca um ffmpeg que recebe frames BGR pelo stdin e escreve um .mp4
# normal, com o fps indicado. use_hardware usa o encoder H264 do proprio
# Pi (muito mais rapido); se nao existir, o chamador tenta outra vez
# com o encoder por software.
def start_encoder_process(output_path, width, height, fps, use_hardware):
    if use_hardware:
        video_codec = "h264_v4l2m2m"
    else:
        video_codec = "libx264"

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-an",
        "-c:v", video_codec,
        # Sem isto, o encoder de hardware do Pi usa o valor por omissao
        # do ffmpeg (200 kbps!) e o video final sai muito pior do que o
        # original. E' preciso em ambos os encoders.
        "-b:v", str(VIDEO_BITRATE),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ]

    if not use_hardware:
        # "veryfast" em vez de "ultrafast": a diferenca de velocidade e'
        # pequena e a imagem fica bastante melhor para o mesmo bitrate.
        ffmpeg_cmd.append("-preset")
        ffmpeg_cmd.append("veryfast")

    ffmpeg_cmd.append(output_path)

    return subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


# Classifica um video: le o original, desenha as caixas e escreve o
# video classificado. Tenta primeiro o encoder de hardware e, se nao
# existir, repete com o de software.
#
# on_progress(frame_index, total_frames) e' chamada de vez em quando,
# para o site mostrar o progresso. should_cancel() e' consultada antes
# de cada inferencia; se devolver True, lanca ClassificationCancelled.
#
# Devolve um resumo com o numero de frames, as deteccoes (por frame
# analisado), o numero de inferencias e o tempo total de inferencia.
def classify_video(model, detection_config, video_path, output_path, frame_step,
                   on_progress=None, should_cancel=None):
    try:
        return _classify_video(
            model, detection_config, video_path, output_path, frame_step,
            on_progress, should_cancel, use_hardware=True
        )
    except HardwareEncoderMissing:
        print("Hardware encoder not available, using software encoder.")
        return _classify_video(
            model, detection_config, video_path, output_path, frame_step,
            on_progress, should_cancel, use_hardware=False
        )


# Erro interno: o ffmpeg morreu por o encoder de hardware nao existir.
class HardwareEncoderMissing(Exception):
    pass


def _classify_video(model, detection_config, video_path, output_path, frame_step,
                    on_progress, should_cancel, use_hardware):
    video_info = read_video_info(video_path)
    total_frames = video_info["frame_count"]
    fps = video_info["fps"]

    conf_threshold = detection_config["conf_threshold"]
    class_names = detection_config["class_names"]

    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    encoder_process = start_encoder_process(
        output_path, video_info["width"], video_info["height"], fps, use_hardware
    )

    frame_index = 0
    current_boxes = []
    detections = []
    inference_count = 0
    inference_seconds = 0.0

    try:
        while True:
            frame_read, frame = capture.read()

            if not frame_read:
                break

            # So' de N em N frames e' que o YOLO corre; entre um
            # resultado e o seguinte, mantem-se a ultima caixa.
            if frame_index % frame_step == 0:
                if should_cancel is not None and should_cancel():
                    raise ClassificationCancelled()

                inference_start = time.time()
                current_boxes = detect_boxes(model, frame, conf_threshold, class_names)
                inference_seconds = inference_seconds + (time.time() - inference_start)
                inference_count = inference_count + 1

                if len(current_boxes) > 0:
                    detections.append({
                        "second": round(frame_index / fps, 2),
                        "frame": frame_index,
                        "boxes": current_boxes,
                    })

                if on_progress is not None:
                    on_progress(frame_index, total_frames)

            draw_boxes(frame, current_boxes)

            try:
                encoder_process.stdin.write(frame.tobytes())
            except BrokenPipeError:
                encoder_process.wait()
                error_text = encoder_process.stderr.read().decode("utf-8", "ignore")

                if use_hardware and "h264_v4l2m2m" in error_text:
                    raise HardwareEncoderMissing()

                raise RuntimeError(f"ffmpeg stopped while writing {output_path}: {error_text.strip()}")

            frame_index = frame_index + 1

    except BaseException:
        # Cancelado ou com erro: fecha o ffmpeg e apaga o ficheiro a meio.
        capture.release()
        _close_encoder_quietly(encoder_process)

        if os.path.exists(output_path):
            os.remove(output_path)

        raise

    capture.release()

    encoder_process.stdin.close()
    encoder_process.wait()

    if encoder_process.returncode != 0:
        error_text = encoder_process.stderr.read().decode("utf-8", "ignore").strip()

        if os.path.exists(output_path):
            os.remove(output_path)

        raise RuntimeError(f"ffmpeg failed while writing {output_path}: {error_text}")

    summary = {
        "frames": frame_index,
        "fps": fps,
        "image_width": video_info["width"],
        "image_height": video_info["height"],
        "detections": detections,
        "inference_count": inference_count,
        "inference_seconds": inference_seconds,
    }
    return summary


def _close_encoder_quietly(encoder_process):
    try:
        encoder_process.stdin.close()
    except Exception:
        pass

    try:
        encoder_process.wait(timeout=10)
    except Exception:
        encoder_process.kill()
