from pathlib import Path
from time import perf_counter

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = PROJECT_ROOT / "videos" / "parking.mp4"
MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n.pt"

model = YOLO(str(MODEL_PATH))

cap = cv2.VideoCapture(str(VIDEO_PATH))

try:
    ret, frame = cap.read()
finally:
    cap.release()

if not ret:
    raise RuntimeError("영상 읽기 실패")

height, width = frame.shape[:2]

print(f"원본 해상도: {width} x {height}")


# 입력 해상도, 신뢰도
TEST_CASES = [
    (640, 0.25),
    (640, 0.10),
    (1280, 0.25),
    (1280, 0.10),
    (1920, 0.25),
    (1920, 0.10)
]


try:
    for imgsz, conf in TEST_CASES:

        start = perf_counter()

        result = model.predict(
            frame,
            imgsz=imgsz,
            conf=conf,
            device="cpu",
            verbose=False
        )[0]

        elapsed = perf_counter() - start

        vehicles = [
            box for box in result.boxes
            if int(box.cls.item()) in (2, 3, 5, 7)
        ]

        print("=" * 40)
        print(f"입력 해상도: {imgsz}")
        print(f"신뢰도: {conf}")
        print(f"전체 탐지 수: {len(result.boxes)}")
        print(f"차량 탐지 수: {len(vehicles)}")
        print(f"추론 시간: {elapsed:.3f}초")

        preview = result.plot()

        cv2.imshow(
            "YOLO Debug",
            cv2.resize(preview, (960, 540))
        )

        # 아무 키나 누르면 다음 설정
        # q를 누르면 종료
        if cv2.waitKey(0) & 0xFF == ord("q"):
            break

finally:
    cv2.destroyAllWindows()