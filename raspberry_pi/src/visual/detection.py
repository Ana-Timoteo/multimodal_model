import os

import yaml
import cv2
from ultralytics import YOLO

from config import V_DETECTION_CONFIG_PATH


# Carrega o ficheiro de configuracao do modelo (caminho, limiar, nomes
# das classes). O model_path e' resolvido em relacao a pasta onde o
# proprio yaml esta, para funcionar seja qual for a pasta a partir de
# onde o main.py e' corrido.
def load_detection_config():
    with open(V_DETECTION_CONFIG_PATH, "r") as config_file:
        config = yaml.safe_load(config_file)

    required_keys = ["model_path", "conf_threshold", "class_names"]

    for key in required_keys:
        if key not in config:
            raise KeyError(f"Missing required config key: {key}")

    if not os.path.isabs(config["model_path"]):
        config_folder = os.path.dirname(os.path.abspath(V_DETECTION_CONFIG_PATH))
        config["model_path"] = os.path.join(config_folder, config["model_path"])

    return config


# Carrega o modelo YOLO a partir da configuracao. So deve ser chamado
# uma vez, no arranque do processo worker, porque carregar o modelo
# e' lento.
def load_model(config):
    print("Loading model:", config["model_path"])
    model = YOLO(config["model_path"])
    return model


# Desenha as caixas delimitadoras e as etiquetas de cada decete na imagem.
def draw_detections(image, boxes, class_names):
    annotated_image = image.copy()

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        class_id = int(box.cls[0])
        class_name = class_names[class_id]
        confidence = float(box.conf[0])
        label = f"{class_name} {confidence:.2f}"

        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated_image, label, (x1, max(y1 - 10, 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

    return annotated_image


# Corre o modelo numa unica imagem e devolve um resumo: o nome do
# ficheiro anotado, a contagem de decetes por classe, o total, e as
# caixas em valores simples (para o .json das deteccoes ao vivo).
def run_detection(model, image_path, output_dir, conf_threshold, class_names):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    results = model(image)[0]
    valid_boxes = []

    for box in results.boxes:
        confidence = float(box.conf[0])
        if confidence >= conf_threshold:
            valid_boxes.append(box)

    annotated_image = draw_detections(image, valid_boxes, class_names)
    image_filename = os.path.basename(image_path)
    annotated_filename = f"visual_photo_detecao_{image_filename}"
    annotated_path = os.path.join(output_dir, annotated_filename)
    cv2.imwrite(annotated_path, annotated_image)

    class_counts = {}
    class_confidences = {}
    box_list = []

    for box in valid_boxes:
        class_id = int(box.cls[0])
        class_name = class_names[class_id]
        confidence = float(box.conf[0])

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        box_list.append({
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
            "class_name": class_name,
            "confidence": round(confidence, 3),
        })

        if class_name in class_counts:
            class_counts[class_name] = class_counts[class_name] + 1
            class_confidences[class_name].append(confidence)
        else:
            class_counts[class_name] = 1
            class_confidences[class_name] = [confidence]

    detection_summary = {
        "annotated_filename": annotated_filename,
        "detections": class_counts,
        "confidences": class_confidences,
        "total_detections": len(valid_boxes),
        "boxes": box_list,
        "image_width": image.shape[1],
        "image_height": image.shape[0],
    }
    return detection_summary
