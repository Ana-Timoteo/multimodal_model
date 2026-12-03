import argparse
import os
import cv2
from ultralytics import YOLO

from config import load_configuration
from detector import detect_on_frame
from visualization import draw_detections


def process_video_file(
    model, video_path, output_path, conf_threshold, class_names
):
    if not os.path.exists(video_path):
        print("Video file not found:", video_path)
        return

    video_capture = cv2.VideoCapture(video_path)

    frame_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_per_second = video_capture.get(cv2.CAP_PROP_FPS)

    if frames_per_second <= 0:
        frames_per_second = 30.0

    fourcc_codec = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        output_path,
        fourcc_codec,
        frames_per_second,
        (frame_width, frame_height),
    )

    print("Processing video file...")

    processed_frames_count = 0
    total_detections_count = 0

    while video_capture.isOpened():
        success, frame = video_capture.read()
        if not success:
            break

        processed_frames_count += 1

        valid_boxes = detect_on_frame(model, frame, conf_threshold)
        total_detections_count += len(valid_boxes)

        annotated_frame = draw_detections(frame, valid_boxes, class_names)
        video_writer.write(annotated_frame)

    video_capture.release()
    video_writer.release()

    print("Video processing finished.")
    print("Total frames processed:", processed_frames_count)
    print("Total detections made:", total_detections_count)
    print("Annotated video saved to:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test YOLO model on a video.")
    parser.add_argument(
        "--video", required=True, help="Path to the video file to classify."
    )
    parser.add_argument(
        "--config", default="config_test.yaml", help="Path to YAML config file."
    )
    parser.add_argument(
        "--output",
        default="annotated_video.mp4",
        help="Path to save output video.",
    )
    arguments = parser.parse_args()

    configuration = load_configuration(arguments.config)

    print("Loading YOLO model:", configuration["model_path"])
    yolo_model = YOLO(configuration["model_path"])

    process_video_file(
        yolo_model,
        arguments.video,
        arguments.output,
        configuration["conf_threshold"],
        configuration["class_names"],
    )