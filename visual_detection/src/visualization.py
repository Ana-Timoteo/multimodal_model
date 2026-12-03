import cv2


def draw_detections(image, boxes, class_names):
    annotated_image = image.copy()

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x1_int, y1_int = int(x1), int(y1)
        x2_int, y2_int = int(x2), int(y2)

        class_id = int(box.cls[0])
        class_name = class_names[class_id]
        confidence = float(box.conf[0])

        label = f"{class_name} {confidence:.2f}"

        cv2.rectangle(
            annotated_image,
            (x1_int, y1_int),
            (x2_int, y2_int),
            (0, 255, 0),
            2,
        )
        cv2.putText(
            annotated_image,
            label,
            (x1_int, max(y1_int - 10, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

    return annotated_image