from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
from ultralytics import YOLO


# ==========================================
# 경로 및 테스트 설정
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models/parking_slot/parking_lot.pt"

IMAGE_PATH = (
    ROOT_DIR
    / "data/datasets/dlp/frames/DJI_0012_000000.jpg"
)

CONFIDENCE = 0.25
IMAGE_SIZE = 640
MAX_DETECTIONS = 1000


def main():

    # 1. 파일 존재 여부 확인
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(IMAGE_PATH)

    # 2. 모델 로딩
    model = YOLO(str(MODEL_PATH))

    print("모델 클래스:", model.names)

    # 3. 이미지 로딩
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise RuntimeError("이미지를 불러올 수 없습니다.")

    # 4. 추론 시작 시간 측정
    start_time = perf_counter()

    # 5. 주차면 탐지
    results = model.predict(
        source=image,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        max_det=MAX_DETECTIONS,
        device="cpu",
        verbose=False
    )

    # 6. 추론 시간 측정
    elapsed = perf_counter() - start_time

    # 7. 탐지 결과 추출
    result = results[0]

    class_counts = Counter(
        result.names[int(class_id)]
        for class_id in result.boxes.cls.tolist()
    )

    # 8. 탐지 결과 출력
    print("=" * 50)
    print("Parking Slot Detection Result")
    print("=" * 50)

    print(f"전체 탐지 수: {len(result.boxes)}")
    print(f"클래스별 탐지 수: {dict(class_counts)}")
    print(f"추론 시간: {elapsed:.3f}s")

    # 9. 탐지 결과 시각화
    annotated = image.copy()

    for box in result.boxes:

        # Bounding Box 좌표 추출
        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        # 클래스 정보 추출
        class_id = int(box.cls.item())
        class_name = result.names[class_id]

        # 주차면 상태별 색상 설정
        if class_name == "space-empty":
            color = (0, 255, 0)

        elif class_name == "space-occupied":
            color = (0, 0, 255)

        else:
            color = (0, 255, 255)

        # 주차면 테두리 그리기
        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            5
        )

    # 10. 화면 크기 조정
    preview = cv2.resize(
        annotated,
        (1280, 720)
    )

    # 11. 결과 화면 출력
    cv2.imshow("Parking Slot YOLO Detection", preview)

    # 12. 윈도우 종료
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()