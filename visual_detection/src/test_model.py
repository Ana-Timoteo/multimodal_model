"""
Script para testar localmente o modelo YOLO11 (best.pt) do projeto vespCV.
Fase 1: correr o modelo sobre um conjunto de imagens estaticas no PC,
sem camara nem GPIO. Adaptado do detection_utils.py e detector.py originais.
"""

import os
import argparse

import cv2
import yaml
from ultralytics import YOLO


# Carregar a configuracao simplificada (caminho do modelo, limiar e nomes das classes).
def load_config(config_path):
    with open(config_path, "r") as config_file:
        config = yaml.safe_load(config_file)

    required_keys = ["model_path", "conf_threshold", "class_names"]
    for key in required_keys:
        if key not in config:
            raise KeyError(f"Missing required config key: {key}")

    return config


# Desenhar as caixas delimitadoras e as etiquetas de cada decete na imagem.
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
        cv2.putText(annotated_image, label, (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    return annotated_image


# Correr o modelo numa unica imagem e devolver as detecoes acima do limiar de confianca.
def detect_on_image(model, image_path, conf_threshold, class_names):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to read image: {image_path}")
        return None, []

    results = model(image)[0]

    valid_boxes = []
    for box in results.boxes:
        confidence = float(box.conf[0])
        if confidence >= conf_threshold:
            valid_boxes.append(box)

    annotated_image = draw_detections(image, valid_boxes, class_names)

    return annotated_image, valid_boxes


# Percorrer uma pasta de imagens, correr o modelo em cada uma e guardar os resultados anotados.
def run_batch_test(model, input_folder, output_folder, conf_threshold, class_names):
    os.makedirs(output_folder, exist_ok=True)

    image_extensions = (".jpg", ".jpeg", ".png")
    image_files = []
    for file_name in os.listdir(input_folder):
        if file_name.lower().endswith(image_extensions):
            image_files.append(file_name)

    if not image_files:
        print(f"No images found in: {input_folder}")
        return

    print(f"Found {len(image_files)} image(s) to test.")

    for file_name in image_files:
        image_path = os.path.join(input_folder, file_name)
        annotated_image, valid_boxes = detect_on_image(model, image_path, conf_threshold, class_names)

        if annotated_image is None:
            continue

        detected_classes = []
        for box in valid_boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            detected_classes.append(f"{class_names[class_id]}({confidence:.2f})")

        if detected_classes:
            print(f"{file_name}: {', '.join(detected_classes)}")
        else:
            print(f"{file_name}: no detection")

        output_path = os.path.join(output_folder, f"annotated_{file_name}")
        cv2.imwrite(output_path, annotated_image)

    print(f"Annotated images saved to: {output_folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the vespCV YOLO11 model on a folder of images.")
    parser.add_argument("--config", default="config_test.yaml", help="Path to the config YAML file.")
    parser.add_argument("--input", default="test_images", help="Folder with images to test.")
    parser.add_argument("--output", default="test_results", help="Folder to save annotated images.")
    args = parser.parse_args()

    config = load_config(args.config)

    print("Loading model:", config["model_path"])
    model = YOLO(config["model_path"])

    run_batch_test(model, args.input, args.output, config["conf_threshold"], config["class_names"])
