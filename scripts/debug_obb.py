from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = PROJECT_ROOT / "videos" / "parking.mp4"
MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n-obb.pt"

model = YOLO(str(MODEL_PATH))

print("모델 클래스:", model.names)

cap = cv2.VideoCapture(str(VIDEO_PATH))

try:
    ret, frame = cap.read()
finally:
    cap.release()

if not ret:
    raise RuntimeError("영상 읽기 실패")


result = model.predict(
    frame,
    imgsz=1280,
    conf=0.15,
    device="cpu",
    verbose=False
)[0]

print("전체 탐지 수:", len(result.obb))

vehicle_count = 0

for box in result.obb:

    class_id = int(box.cls.item())
    class_name = model.names[class_id]
    confidence = float(box.conf.item())

    if class_name in ("small vehicle", "large vehicle"):

        vehicle_count += 1

        print(
            class_name,
            round(confidence, 2)
        )

print("차량 탐지 수:", vehicle_count)

try:
    cv2.imshow("OBB Debug", result.plot())
    cv2.waitKey(0)
finally:
    cv2.destroyAllWindows()