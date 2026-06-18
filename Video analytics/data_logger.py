from ultralytics import YOLO
import cv2
import pandas as pd
from datetime import datetime
import os
import time

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# CSV path
csv_file = "Datasets/analytics.csv"

# Create CSV if it doesn't exist
if not os.path.exists(csv_file):
    df = pd.DataFrame(columns=["Timestamp", "Persons", "Phones"])
    df.to_csv(csv_file, index=False)

# Save every 5 seconds
last_save = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera Error")
        break

    # YOLO Detection
    results = model(frame, conf=0.5, verbose=False)

    person_count = 0
    phone_count = 0

    annotated_frame = results[0].plot()

    # Count objects
    for r in results:

        for box in r.boxes:

            cls = int(box.cls[0])
            class_name = model.names[cls]

            if class_name == "person":
                person_count += 1

            elif class_name == "cell phone":
                phone_count += 1

    # Display counts
    cv2.putText(
        annotated_frame,
        f"Persons: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Phones: {phone_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    # Auto Save Every 5 Seconds
    if time.time() - last_save >= 5:

        data = pd.DataFrame({
            "Timestamp": [datetime.now()],
            "Persons": [person_count],
            "Phones": [phone_count]
        })

        data.to_csv(
            csv_file,
            mode='a',
            header=False,
            index=False
        )

        print("Data Saved!")

        last_save = time.time()

    cv2.imshow("Analytics Logger", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()