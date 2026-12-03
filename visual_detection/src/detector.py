import cv2


def filter_valid_boxes(results, conf_threshold):
    valid_boxes = []
    for box in results.boxes:
        confidence = float(box.conf[0])
        if confidence >= conf_threshold:
            valid_boxes.append(box)
    return valid_boxes


def detect_on_frame(model, frame, conf_threshold):
    results = model(frame, verbose=False)[0]
    return filter_valid_boxes(results, conf_threshold)