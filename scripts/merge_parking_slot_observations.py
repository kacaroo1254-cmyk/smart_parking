import json
from pathlib import Path

import cv2
import numpy as np


# ==========================================
# 경로 및 설정
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data/datasets/dlp"

REFERENCE_PATH = (
    DATA_DIR
    / "frames/DJI_0012_000000.jpg"
)

BASE_PATH = (
    DATA_DIR
    / "annotations/DJI_0012_000000_slots_review_draft.json"
)

OBSERVATIONS_PATH = (
    DATA_DIR
    / "annotations/DJI_0012_multiframe_observations.json"
)

OUTPUT_PATH = (
    DATA_DIR
    / "annotations/DJI_0012_slots_merged_v2_draft.json"
)

MIN_CONFIDENCE = 0.60
MIN_COVERAGE = 0.75
MIN_GROWTH = 1.20

MIN_AGREEMENT_IOU = 0.65
MAX_OTHER_OVERLAP = 0.35


# ==========================================
# Polygon 면적 계산
# ==========================================

def polygon_area(polygon):

    points = np.array(
        polygon,
        dtype=np.float32
    )

    return abs(
        cv2.contourArea(points)
    )


# ==========================================
# Polygon 교집합 면적 계산
# ==========================================

def intersection_area(polygon_a, polygon_b):

    points_a = cv2.convexHull(
        np.array(polygon_a, dtype=np.float32)
    )

    points_b = cv2.convexHull(
        np.array(polygon_b, dtype=np.float32)
    )

    area, _ = cv2.intersectConvexConvex(
        points_a,
        points_b
    )

    return max(0.0, float(area))


# ==========================================
# Polygon IoU 계산
# ==========================================

def calculate_iou(polygon_a, polygon_b):

    intersection = intersection_area(
        polygon_a,
        polygon_b
    )

    union = (
        polygon_area(polygon_a)
        + polygon_area(polygon_b)
        - intersection
    )

    return intersection / union if union > 0 else 0.0


def main():

    # 1. 기존 주차면 데이터 로딩
    with BASE_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    deleted_ids = set(
        data.get("deleted_ids", [])
    )

    slots = [
        slot
        for slot in data["parking_slots"]
        if slot["id"] not in deleted_ids
    ]

    # 2. 다중 프레임 관측 데이터 로딩
    with OBSERVATIONS_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        observations = json.load(file)["observations"]

    # 3. 보완 후보 관측 데이터 추출
    candidates = [
        observation
        for observation in observations
        if (
                observation["confidence"] >= MIN_CONFIDENCE
                and observation["source_frame"] != REFERENCE_PATH.name
        )
    ]

    repaired_count = 0

    print(f"기존 주차면: {len(slots)}")
    print(f"전체 관측 수: {len(observations)}")
    print(f"보완 후보 관측 수: {len(candidates)}")

    # 4. 기존 주차면 반복 분석
    for slot in slots:

        # 경계에 걸린 주차면만 보완
        if "image_boundary" not in slot["review_reasons"]:
            continue

        # 사용자가 검수한 주차면은 유지
        if slot["review_status"] == "reviewed":
            continue

        old_polygon = slot["polygon"]
        old_area = polygon_area(old_polygon)

        if old_area <= 0:
            continue

        valid_candidates = []

        # 5. 동일 주차면 후보 탐색
        for candidate in candidates:

            new_polygon = candidate["polygon"]
            new_area = polygon_area(new_polygon)

            if new_area < old_area * MIN_GROWTH:
                continue

            intersection = intersection_area(
                old_polygon,
                new_polygon
            )

            coverage = intersection / old_area

            if coverage < MIN_COVERAGE:
                continue

            # 6. 다른 주차면과 충돌 여부 검사
            conflict = False

            for other_slot in slots:

                if other_slot["id"] == slot["id"]:
                    continue

                other_polygon = other_slot["polygon"]
                other_area = polygon_area(other_polygon)

                min_area = min(
                    new_area,
                    other_area
                )

                if min_area <= 0:
                    continue

                overlap = intersection_area(
                    new_polygon,
                    other_polygon
                ) / min_area

                if overlap >= MAX_OTHER_OVERLAP:

                    conflict = True
                    break

            if not conflict:
                valid_candidates.append(candidate)

        # 7. 서로 다른 프레임의 후보 일치 여부 검사
        supported_candidates = []

        for candidate in valid_candidates:

            for other in valid_candidates:

                if (
                    candidate["source_frame"]
                    == other["source_frame"]
                ):
                    continue

                agreement = calculate_iou(
                    candidate["polygon"],
                    other["polygon"]
                )

                if agreement >= MIN_AGREEMENT_IOU:

                    supported_candidates.append(
                        candidate
                    )

                    break

        if not supported_candidates:
            continue

        # 8. 가장 적합한 보완 후보 선택
        best = max(
            supported_candidates,
            key=lambda item: (
                not item["image_boundary"],
                polygon_area(item["polygon"]),
                item["confidence"]
            )
        )

        # 9. 기존 좌표 보존 및 Polygon 보완
        slot["previous_polygon"] = old_polygon

        slot["polygon"] = best["polygon"]

        points = np.array(
            slot["polygon"],
            dtype=np.float32
        )

        slot["bbox"] = [
            float(points[:, 0].min()),
            float(points[:, 1].min()),
            float(points[:, 0].max()),
            float(points[:, 1].max())
        ]

        slot["geometry_source"] = (
            best["source_frame"]
        )

        slot["geometry_repaired"] = True

        # 보완 후에도 경계에 걸려 있는지 기록
        slot["geometry_partial"] = bool(
            best["image_boundary"]
        )

        if slot["geometry_partial"]:

            if "partial_geometry" not in slot["review_reasons"]:

                slot["review_reasons"].append(
                    "partial_geometry"
                )

        if "geometry_repaired" not in slot["review_reasons"]:

            slot["review_reasons"].append(
                "geometry_repaired"
            )

        repaired_count += 1

        print(
            f"보완 완료: ID {slot['id']} | "
            f"Source: {best['source_frame']}"
        )

    # 10. 병합 결과 JSON 저장
    data["parking_slots"] = slots
    data["total_slots"] = len(slots)
    data["repaired_count"] = repaired_count
    data["review_stage"] = "merged_draft"

    with OUTPUT_PATH.open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )

    # 11. 처리 결과 출력
    print("=" * 50)
    print("Parking Slot Merge Result")
    print("=" * 50)
    print(f"전체 주차면: {len(slots)}")
    print(f"보완 주차면: {repaired_count}")
    print(f"삭제 ID 유지: {len(deleted_ids)}")
    print(f"저장 경로: {OUTPUT_PATH}")

    # 12. 기준 이미지 로딩
    image = cv2.imread(str(REFERENCE_PATH))

    if image is None:
        raise RuntimeError("기준 이미지 로딩 실패")

    # 13. 보완된 주차면 시각화
    for slot in slots:

        color = (
            (0, 255, 0)
            if slot.get("geometry_repaired")
            else (255, 255, 0)
        )

        polygon = np.array(
            slot["polygon"],
            dtype=np.int32
        )

        cv2.polylines(
            image,
            [polygon],
            True,
            color,
            5
        )

        # 보완 이전 영역 표시
        if slot.get("geometry_repaired"):

            previous = np.array(
                slot["previous_polygon"],
                dtype=np.int32
            )

            cv2.polylines(
                image,
                [previous],
                True,
                (0, 165, 255),
                3
            )

    # 14. 결과 화면 출력
    preview = cv2.resize(
        image,
        (1280, 720)
    )

    cv2.imshow(
        "Parking Slot Merge Result",
        preview
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()