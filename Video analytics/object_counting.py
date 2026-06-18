from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.5, verbose=False)

    person_count = 0
    phone_count = 0

    annotated_frame = results[0].plot()

    for r in results:
        for box in r.boxes:

            cls = int(box.cls[0])
            class_name = model.names[cls]

            if class_name == "person":
                person_count += 1

            if class_name == "cell phone":
                phone_count += 1

    cv2.putText(
        annotated_frame,
        f"Persons: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Phones: {phone_count}",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )

    cv2.imshow("Analytics Dashboard", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()