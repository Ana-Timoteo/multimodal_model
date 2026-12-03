import argparse
import os
import cv2
from ultralytics import YOLO

from config import load_configuration
from detector import detect_on_frame
from visualization import draw_detections


def run_batch_test(
    model, input_folder, output_folder, conf_threshold, class_names
):
    os.makedirs(output_folder, exist_ok=True)

    image_extensions = (".jpg", ".jpeg", ".png")
    image_files = [
        f for f in os.listdir(input_folder) if f.lower().endswith(image_extensions)
    ]

    if not image_files:
        print("No images found in folder:", input_folder)
        return

    print("Found images to process:", len(image_files))

    for file_name in image_files:
        image_path = os.path.join(input_folder, file_name)
        image = cv2.imread(image_path)

        if image is None:
            print("Failed to read image:", image_path)
            continue

        valid_boxes = detect_on_frame(model, image, conf_threshold)
        annotated_image = draw_detections(image, valid_boxes, class_names)

        detected_classes = [
            f"{class_names[int(b.cls[0])]}({float(b.conf[0]):.2f})"
            for b in valid_boxes
        ]

        if detected_classes:
            print(file_name, ":", ", ".join(detected_classes))
        else:
            print(file_name, ": no detection")

        output_path = os.path.join(output_folder, f"annotated_{file_name}")
        cv2.imwrite(output_path, annotated_image)

    print("Annotated images saved to folder:", output_folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test YOLO model on image folder."
    )
    parser.add_argument(
        "--config", default="config_test.yaml", help="Path to YAML config file."
    )
    parser.add_argument(
        "--input", default="test_images", help="Folder with test images."
    )
    parser.add_argument(
        "--output", default="test_results", help="Folder to save results."
    )
    arguments = parser.parse_args()

    configuration = load_configuration(arguments.config)

    print("Loading YOLO model:", configuration["model_path"])
    yolo_model = YOLO(configuration["model_path"])

    run_batch_test(
        yolo_model,
        arguments.input,
        arguments.output,
        configuration["conf_threshold"],
        configuration["class_names"],
    )