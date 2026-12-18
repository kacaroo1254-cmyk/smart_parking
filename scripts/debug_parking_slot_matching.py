import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from scripts.debug_dlp import read_first_annotation


# ==========================================
# 경로 및 환경 설정
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

IMAGE_PATH = (
    ROOT_DIR
    / "data/datasets/dlp/frames/DJI_0012_000000.jpg"
)

ANNOTATION_PATH = (
    ROOT_DIR
    / "data/datasets/dlp/annotations"
    / "DJI_0012_slots_merged_v2_draft.json"
)

VEHICLE_TYPES = {
    "Car",
    "Bus",
    "Medium Vehicle"
}

MIN_SLOT_COVERAGE = 0.35
MIN_VEHICLE_COVERAGE = 0.60
MIN_SMALL_VEHICLE_COVERAGE = 0.15

AMBIGUOUS_COVERAGE = 0.05

STATE_COLORS = {
    "EMPTY": (0, 255, 0),
    "OCCUPIED": (0, 0, 255),
    "UNKNOWN": (0, 165, 255)
}

VEHICLE_COLOR = (255, 255, 0)


# ==========================================
# Polygon 면적 계산
# ==========================================

def polygon_area(polygon):

    points = np.array(
        polygon,
        dtype=np.float32
    )

    return abs(cv2.contourArea(points))


# ==========================================
# Polygon 교집합 계산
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
# 주차면 좌표 품질 검사
# ==========================================

def is_complete_slot(slot, width, height):

    # 자동 보완 이후에도 불완전한 주차면
    if slot.get("geometry_partial", False):
        return False

    # 보완되지 않은 기존 경계 주차면
    if (
        not slot.get("geometry_repaired", False)
        and "image_boundary" in slot.get(
            "review_reasons", []
        )
    ):
        return False

    polygon = np.array(
        slot["polygon"],
        dtype=np.float32
    )

    # 유효하지 않은 좌표 검사
    if (
        polygon.shape != (4, 2)
        or not np.isfinite(polygon).all()
        or polygon_area(polygon) <= 0
    ):
        return False

    if not cv2.isContourConvex(polygon):
        return False

    # 현재 영상 범위를 벗어난 주차면 검사
    if (
        np.any(polygon[:, 0] < 0)
        or np.any(polygon[:, 0] >= width)
        or np.any(polygon[:, 1] < 0)
        or np.any(polygon[:, 1] >= height)
    ):
        return False

    return True


# ==========================================
# 차량 및 주차면 중첩 비율 계산
# ==========================================

def calculate_overlap(slot_polygon, vehicle_polygon):

    slot_area = polygon_area(slot_polygon)

    vehicle_area = polygon_area(vehicle_polygon)

    intersection = intersection_area(
        slot_polygon,
        vehicle_polygon
    )

    slot_coverage = (
        intersection / slot_area
        if slot_area > 0
        else 0.0
    )

    vehicle_coverage = (
        intersection / vehicle_area
        if vehicle_area > 0
        else 0.0
    )

    return slot_coverage, vehicle_coverage


# ==========================================
# 개별 주차면 점유 상태 판단
# ==========================================

def determine_occupancy(slot_polygon, vehicles):

    max_coverage = 0.0

    for vehicle in vehicles:

        slot_coverage, vehicle_coverage = (
            calculate_overlap(
                slot_polygon,
                vehicle["polygon"]
            )
        )

        max_coverage = max(
            max_coverage,
            slot_coverage
        )

        # 주차면이 차량에 의해 충분히 점유됨
        if slot_coverage >= MIN_SLOT_COVERAGE:

            return "OCCUPIED"

        # 작은 차량이 주차면에 대부분 포함됨
        if (
            vehicle_coverage >= MIN_VEHICLE_COVERAGE
            and slot_coverage >= MIN_SMALL_VEHICLE_COVERAGE
        ):

            return "OCCUPIED"

    # 차량과 주차면이 일부 겹치지만 판단이 어려운 경우
    if max_coverage >= AMBIGUOUS_COVERAGE:

        return "UNKNOWN"

    return "EMPTY"


def main():

    # 1. 이미지 로딩
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise RuntimeError("이미지 로딩 실패")

    height, width = image.shape[:2]

    # 2. 주차면 JSON 로딩
    with ANNOTATION_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    if (
        data["width"] != width
        or data["height"] != height
    ):
        raise RuntimeError("기준 이미지 해상도 불일치")

    deleted_ids = set(
        data.get("deleted_ids", [])
    )

    slots = [
        slot
        for slot in data["parking_slots"]
        if slot["id"] not in deleted_ids
    ]

    # 3. DLP XML 첫 프레임 로딩
    annotation = read_first_annotation()

    frame_id = int(annotation.get("id"))

    if frame_id != 0:
        raise RuntimeError("기준 프레임 번호 불일치")

    # 4. 차량 Ground Truth Polygon 추출
    vehicles = []

    corners = (
        "front_left",
        "front_right",
        "rear_right",
        "rear_left"
    )

    for trajectory in annotation.findall("trajectory"):

        vehicle_type = trajectory.get("type")

        if vehicle_type not in VEHICLE_TYPES:
            continue

        polygon = np.array([
            (
                float(trajectory.attrib[f"{corner}_x"]),
                float(trajectory.attrib[f"{corner}_y"])
            )
            for corner in corners
        ], dtype=np.float32)

        if (
            not np.isfinite(polygon).all()
            or polygon_area(polygon) <= 0
            or not cv2.isContourConvex(polygon)
        ):
            continue

        vehicles.append({
            "type": vehicle_type,
            "polygon": polygon
        })

    if not vehicles:
        raise RuntimeError("유효한 차량 Annotation 없음")

    # 5. 검증 결과 초기화
    state_counts = Counter()
    unknown_reasons = Counter()

    annotated = image.copy()

    # 6. 주차면별 점유 상태 판정
    for slot in slots:

        polygon = slot["polygon"]

        if not is_complete_slot(
            slot,
            width,
            height
        ):

            state = "UNKNOWN"

            unknown_reasons["incomplete_geometry"] += 1

        else:

            state = determine_occupancy(
                polygon,
                vehicles
            )

            if state == "UNKNOWN":
                unknown_reasons["ambiguous_overlap"] += 1

        state_counts[state] += 1

        # 7. 주차면 상태 시각화
        points = np.array(
            polygon,
            dtype=np.int32
        )

        cv2.polylines(
            annotated,
            [points],
            True,
            STATE_COLORS[state],
            5
        )

    # 8. 차량 Polygon 시각화용 이미지 생성
    vehicle_preview = annotated.copy()

    for vehicle in vehicles:

        polygon = vehicle["polygon"].astype(
            np.int32
        )

        cv2.polylines(
            vehicle_preview,
            [polygon],
            True,
            VEHICLE_COLOR,
            3
        )

    # 9. 결과 출력
    print("=" * 60)
    print("Parking Slot Matching Result")
    print("=" * 60)

    print(f"Frame ID: {frame_id}")
    print(f"Registered Slots: {len(slots)}")
    print(f"Annotated Vehicles: {len(vehicles)}")

    print(f"EMPTY: {state_counts['EMPTY']}")
    print(f"OCCUPIED: {state_counts['OCCUPIED']}")
    print(f"UNKNOWN: {state_counts['UNKNOWN']}")

    print("Unknown Reasons:", dict(unknown_reasons))

    # 10. 사용자 화면 출력
    show_vehicles = False

    while True:

        display = (
            vehicle_preview
            if show_vehicles
            else annotated
        )

        preview = cv2.resize(
            display,
            (1280, 720)
        )

        cv2.imshow(
            "Parking Slot Matching",
            preview
        )

        key = cv2.waitKey(0) & 0xFF

        if key == ord("v"):

            show_vehicles = not show_vehicles

        elif key == ord("q"):

            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()