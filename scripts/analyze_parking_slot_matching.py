
import json
from collections import Counter

import cv2
import numpy as np

from scripts.debug_dlp import read_first_annotation

from scripts.debug_parking_slot_matching import (
    IMAGE_PATH,
    ANNOTATION_PATH,
    VEHICLE_TYPES,
    polygon_area,
    is_complete_slot,
    calculate_overlap,
    determine_occupancy
)


# ==========================================
# 경로 설정
# ==========================================

PROPOSAL_PATH = (
    ANNOTATION_PATH.parent
    / "DJI_0012_000000_slots_proposals.json"
)

OUTPUT_PATH = (
    ANNOTATION_PATH.parent
    / "DJI_0012_matching_analysis.json"
)


# ==========================================
# JSON 로딩
# ==========================================

def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


# ==========================================
# 상태값 표준화
# ==========================================

def normalize_state(state):

    value = str(state).strip().upper()

    return {
        "EMPTY": "EMPTY",
        "OCCUPIED": "OCCUPIED",
        "SPACE-EMPTY": "EMPTY",
        "SPACE-OCCUPIED": "OCCUPIED"
    }.get(value, "UNKNOWN")


# ==========================================
# 차량 Ground Truth 로딩
# ==========================================

def load_vehicles():

    annotation = read_first_annotation()

    frame_id = int(annotation.get("id"))

    if frame_id != 0:
        raise RuntimeError("기준 프레임 번호 불일치")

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

    return frame_id, vehicles


# ==========================================
# 가장 많이 겹치는 차량 분석
# ==========================================

def find_best_overlap(slot_polygon, vehicles):

    result = {
        "slot_coverage": 0.0,
        "vehicle_coverage": 0.0,
        "vehicle_type": None
    }

    for vehicle in vehicles:

        slot_coverage, vehicle_coverage = (
            calculate_overlap(
                slot_polygon,
                vehicle["polygon"]
            )
        )

        if slot_coverage > result["slot_coverage"]:

            result = {
                "slot_coverage": float(slot_coverage),
                "vehicle_coverage": float(vehicle_coverage),
                "vehicle_type": vehicle["type"]
            }

    return result


# ==========================================
# 주차면 상태 비교
# ==========================================

def compare_states(yolo_state, matching_state):

    if (
        yolo_state == "UNKNOWN"
        or matching_state == "UNKNOWN"
    ):
        return "UNDETERMINED"

    if yolo_state == matching_state:
        return "AGREEMENT"

    return "DISAGREEMENT"


# ==========================================
# 개별 주차면 분석
# ==========================================

def analyze_slot(slot, proposal, vehicles, width, height):

    yolo_state = normalize_state(
        proposal.get("state")
    )

    reviewed_state = normalize_state(
        slot.get("state")
    )

    unknown_reason = None

    overlap = {
        "slot_coverage": None,
        "vehicle_coverage": None,
        "vehicle_type": None
    }

    if not is_complete_slot(slot, width, height):

        matching_state = "UNKNOWN"
        unknown_reason = "incomplete_geometry"

    else:

        matching_state = determine_occupancy(
            slot["polygon"],
            vehicles
        )

        overlap = find_best_overlap(
            slot["polygon"],
            vehicles
        )

        if matching_state == "UNKNOWN":
            unknown_reason = "ambiguous_overlap"

    comparison = compare_states(
        yolo_state,
        matching_state
    )

    return {
        "id": slot["id"],
        "yolo_state": yolo_state,
        "reviewed_state": reviewed_state,
        "matching_state": matching_state,
        "comparison": comparison,
        "unknown_reason": unknown_reason,
        "best_overlap": overlap,
        "confidence": proposal.get("confidence"),
        "review_status": slot.get("review_status"),
        "geometry_repaired": slot.get(
            "geometry_repaired", False
        ),
        "geometry_partial": slot.get(
            "geometry_partial", False
        )
    }


# ==========================================
# 메인
# ==========================================

def main():

    # 1. 기준 이미지 로딩
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise RuntimeError("이미지 로딩 실패")

    height, width = image.shape[:2]

    # 2. 주차면 데이터 로딩
    data = load_json(ANNOTATION_PATH)

    proposal_data = load_json(PROPOSAL_PATH)

    if (
        data["width"] != width
        or data["height"] != height
    ):
        raise RuntimeError("기준 이미지 해상도 불일치")

    proposal_map = {
        slot["id"]: slot
        for slot in proposal_data["parking_slots"]
    }

    deleted_ids = set(
        data.get("deleted_ids", [])
    )

    slots = [
        slot
        for slot in data["parking_slots"]
        if slot["id"] not in deleted_ids
    ]

    # 3. 차량 Annotation 로딩
    frame_id, vehicles = load_vehicles()

    # 4. 결과 초기화
    results = []

    yolo_counts = Counter()
    matching_counts = Counter()
    comparison_counts = Counter()
    unknown_reasons = Counter()

    # 5. 주차면별 분석
    for slot in slots:

        proposal = proposal_map.get(
            slot["id"], {}
        )

        result = analyze_slot(
            slot,
            proposal,
            vehicles,
            width,
            height
        )

        results.append(result)

        yolo_counts[result["yolo_state"]] += 1

        matching_counts[
            result["matching_state"]
        ] += 1

        comparison_counts[
            result["comparison"]
        ] += 1

        if result["unknown_reason"]:

            unknown_reasons[
                result["unknown_reason"]
            ] += 1

    # 6. 상태 일치율 계산
    agreement = comparison_counts["AGREEMENT"]

    disagreement = comparison_counts["DISAGREEMENT"]

    undetermined = comparison_counts["UNDETERMINED"]

    comparable = agreement + disagreement

    agreement_rate = (
        agreement / comparable * 100
        if comparable
        else 0.0
    )

    # 7. 집중 검수 대상 추출
    disagreements = [
        result
        for result in results
        if result["comparison"] == "DISAGREEMENT"
    ]

    ambiguous_slots = [
        result
        for result in results
        if result["unknown_reason"] == "ambiguous_overlap"
    ]

    incomplete_slots = [
        result
        for result in results
        if result["unknown_reason"] == "incomplete_geometry"
    ]

    # 8. 전체 결과 출력
    print("=" * 70)
    print("Parking Slot Matching Analysis")
    print("=" * 70)

    print(f"Frame ID              : {frame_id}")
    print(f"Registered Slots      : {len(slots)}")
    print(f"Annotated Vehicles    : {len(vehicles)}")
    print(f"Deleted Slots         : {len(deleted_ids)}")

    print("\n[State Comparison]")

    print(f"{'State':<15}{'YOLO':>10}{'Matching':>12}")

    for state in ("EMPTY", "OCCUPIED", "UNKNOWN"):

        print(
            f"{state:<15}"
            f"{yolo_counts[state]:>10}"
            f"{matching_counts[state]:>12}"
        )

    print("\n[Comparison Result]")

    print(f"Agreement             : {agreement}")
    print(f"Disagreement          : {disagreement}")
    print(f"Undetermined          : {undetermined}")
    print(f"Comparable Slots      : {comparable}")
    print(f"Agreement Rate        : {agreement_rate:.2f}%")

    print("\n[Unknown Reasons]")

    for reason, count in unknown_reasons.items():
        print(f"{reason:<25}: {count}")

    # 9. 불일치 주차면 상세 출력
    print("\n[Disagreement Slots]")

    for result in disagreements:

        overlap = result["best_overlap"]

        print(
            f"ID: {result['id']:>3} | "
            f"YOLO: {result['yolo_state']:<8} | "
            f"Matching: {result['matching_state']:<8} | "
            f"Slot: {overlap['slot_coverage']:.3f} | "
            f"Vehicle: {overlap['vehicle_coverage']:.3f}"
        )

    # 10. 모호한 주차면 상세 출력
    print("\n[Ambiguous Slots]")

    for result in ambiguous_slots:

        overlap = result["best_overlap"]

        print(
            f"ID: {result['id']:>3} | "
            f"YOLO: {result['yolo_state']:<8} | "
            f"Slot: {overlap['slot_coverage']:.3f} | "
            f"Vehicle: {overlap['vehicle_coverage']:.3f}"
        )

    # 11. 분석 결과 저장
    output = {
        "frame_id": frame_id,
        "total_slots": len(slots),
        "total_vehicles": len(vehicles),
        "deleted_ids": sorted(deleted_ids),
        "yolo_counts": dict(yolo_counts),
        "matching_counts": dict(matching_counts),
        "comparison_counts": dict(comparison_counts),
        "agreement_rate": agreement_rate,
        "unknown_reasons": dict(unknown_reasons),
        "disagreement_ids": [
            result["id"]
            for result in disagreements
        ],
        "ambiguous_ids": [
            result["id"]
            for result in ambiguous_slots
        ],
        "incomplete_ids": [
            result["id"]
            for result in incomplete_slots
        ],
        "results": results
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 70)
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
