import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from ultralytics import YOLO


# ==========================================
# 경로 및 설정값
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT_DIR
    / "models/parking_slot/parking_lot.pt"
)

IMAGE_PATH = (
    ROOT_DIR
    / "data/datasets/dlp/frames/DJI_0012_000000.jpg"
)

OUTPUT_PATH = (
    ROOT_DIR
    / "data/datasets/dlp/annotations"
    / "DJI_0012_000000_slots_proposals.json"
)

CONFIDENCE = 0.25
IMAGE_SIZE = 1280
MAX_DETECTIONS = 1000

REVIEW_CONFIDENCE = 0.60
DUPLICATE_IOU = 0.50

EMPTY_COLOR = (0, 255, 0)
OCCUPIED_COLOR = (0, 0, 255)
REVIEW_COLOR = (0, 165, 255)


# ==========================================
# Bounding Box 중첩 비율 계산
# ==========================================

def calculate_iou(box_a, box_b):

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area_a = (
        (box_a[2] - box_a[0])
        * (box_a[3] - box_a[1])
    )

    area_b = (
        (box_b[2] - box_b[0])
        * (box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def main():

    # 1. 파일 존재 여부 확인
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(IMAGE_PATH)

    if OUTPUT_PATH.exists():
        raise FileExistsError(OUTPUT_PATH)

    # 2. 이미지 로딩
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise RuntimeError("이미지를 불러올 수 없습니다.")

    height, width = image.shape[:2]

    # 3. YOLO 모델 로딩
    model = YOLO(str(MODEL_PATH))

    # 4. 추론 시작 시간 측정
    start_time = perf_counter()

    # 5. 주차면 자동 탐지
    result = model.predict(
        source=image,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        max_det=MAX_DETECTIONS,
        device="cpu",
        verbose=False
    )[0]

    elapsed = perf_counter() - start_time

    # 6. 주차면 저장 리스트 생성
    parking_slots = []

    # 7. 탐지 좌표 및 클래스 추출
    for box in result.boxes:

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width - 1, x2)
        y2 = min(height - 1, y2)

        if x1 >= x2 or y1 >= y2:
            continue

        confidence = float(box.conf.item())

        class_id = int(box.cls.item())
        class_name = result.names[class_id]

        state = {
            "space-empty": "empty",
            "space-occupied": "occupied"
        }[class_name]

        # 8. Bounding Box를 Polygon으로 변환
        polygon = [
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
        ]

        # 9. 낮은 신뢰도 검사
        review_reasons = []

        if confidence < REVIEW_CONFIDENCE:
            review_reasons.append("low_confidence")

        # 이미지 경계에 걸친 주차면 검사
        if (
            x1 <= 2
            or y1 <= 2
            or x2 >= width - 3
            or y2 >= height - 3
        ):
            review_reasons.append("image_boundary")

        # 10. 주차면 데이터 생성
        parking_slots.append({
            "id": len(parking_slots) + 1,
            "bbox": [x1, y1, x2, y2],
            "polygon": polygon,
            "state": state,
            "confidence": round(confidence, 4),
            "review_status": "unreviewed",
            "review_reasons": review_reasons
        })

    # 11. 중복 탐지 후보 검사
    for i in range(len(parking_slots)):

        for j in range(i + 1, len(parking_slots)):

            slot_a = parking_slots[i]
            slot_b = parking_slots[j]

            iou = calculate_iou(
                slot_a["bbox"],
                slot_b["bbox"]
            )

            if iou >= DUPLICATE_IOU:

                for slot in (slot_a, slot_b):

                    if "possible_duplicate" not in slot["review_reasons"]:

                        slot["review_reasons"].append(
                            "possible_duplicate"
                        )

    # 12. 클래스별 탐지 수 계산
    class_counts = Counter(
        slot["state"]
        for slot in parking_slots
    )

    review_count = sum(
        bool(slot["review_reasons"])
        for slot in parking_slots
    )

    # 13. JSON 데이터 구성
    output = {
        "image": IMAGE_PATH.name,
        "width": width,
        "height": height,
        "source": "yolo_prediction",
        "model": MODEL_PATH.name,
        "image_size": IMAGE_SIZE,
        "confidence_threshold": CONFIDENCE,
        "review_confidence": REVIEW_CONFIDENCE,
        "duplicate_iou": DUPLICATE_IOU,
        "total_slots": len(parking_slots),
        "parking_slots": parking_slots
    }

    # 14. JSON 저장
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=4
        )

    # 15. 탐지 결과 출력
    print("=" * 60)
    print("Automatic Parking Slot Labeling")
    print("=" * 60)

    print(f"전체 주차면: {len(parking_slots)}")
    print(f"빈 주차면: {class_counts['empty']}")
    print(f"점유 주차면: {class_counts['occupied']}")
    print(f"집중 검수 대상: {review_count}")
    print(f"추론 시간: {elapsed:.3f}s")
    print(f"저장 경로: {OUTPUT_PATH}")

    # 16. 주차면 시각화
    annotated = image.copy()

    for slot in parking_slots:

        if slot["review_reasons"]:
            color = REVIEW_COLOR

        elif slot["state"] == "empty":
            color = EMPTY_COLOR

        else:
            color = OCCUPIED_COLOR

        polygon = np.array(
            slot["polygon"],
            dtype=np.int32
        )

        cv2.polylines(
            annotated,
            [polygon],
            True,
            color,
            5
        )

    # 17. 결과 화면 출력
    preview = cv2.resize(
        annotated,
        (1280, 720)
    )

    cv2.imshow(
        "Automatic Parking Slot Labeling",
        preview
    )

    # 18. 프로그램 종료
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()