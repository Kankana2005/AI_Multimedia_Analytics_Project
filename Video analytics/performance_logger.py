from ultralytics import YOLO
import cv2
import time

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:

    start_time = time.time()

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.5, verbose=False)

    inference_time = (time.time() - start_time) * 1000

    fps = 1 / (time.time() - start_time)

    detection_count = len(results[0].boxes)

    annotated_frame = results[0].plot()

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.2f}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Inference: {inference_time:.1f} ms",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Detections: {detection_count}",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,255),
        2
    )

    cv2.imshow("Performance Analytics", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()