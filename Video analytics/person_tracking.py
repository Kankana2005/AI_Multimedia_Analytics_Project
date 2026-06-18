from ultralytics import YOLO
import supervision as sv
import cv2

# Load model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Tracker
tracker = sv.ByteTrack()

# Box annotator
box_annotator = sv.BoxAnnotator()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)[0]

    detections = sv.Detections.from_ultralytics(results)

    detections = tracker.update_with_detections(detections)

    labels = []

    for tracker_id in detections.tracker_id:
        labels.append(f"ID {tracker_id}")

    annotated_frame = box_annotator.annotate(
        scene=frame,
        detections=detections
    )

    for i, box in enumerate(detections.xyxy):

        x1, y1, x2, y2 = map(int, box)

        cv2.putText(
            annotated_frame,
            labels[i],
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imshow("Person Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()