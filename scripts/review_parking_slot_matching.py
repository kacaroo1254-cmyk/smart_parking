import json
from collections import Counter

import cv2
import numpy as np

from scripts.debug_parking_slot_matching import (
    IMAGE_PATH,
    ANNOTATION_PATH,
    VEHICLE_TYPES,
    polygon_area,
    calculate_overlap,
    is_complete_slot,
    determine_occupancy,
    read_first_annotation
)


# ==========================================
# 1. 환경 설정
# ==========================================

OUTPUT_PATH = (
    ANNOTATION_PATH.parent
    / "DJI_0012_matching_review.json"
)

PROPOSAL_PATH = (
    ANNOTATION_PATH.parent
    / "DJI_0012_000000_slots_proposals.json"
)

WINDOW_NAME = "Parking Slot Matching Review"

SLOT_COLOR = (0, 165, 255)
PREVIOUS_COLOR = (0, 255, 255)
VEHICLE_COLOR = (255, 255, 0)

PADDING = 100


# ==========================================
# 2. JSON 로딩
# ==========================================

def load_json(path):

    with path.open("r", encoding="utf-8") as file:

        return json.load(file)


# ==========================================
# 3. 차량 Annotation 로딩
# ==========================================

def load_vehicles():

    annotation = read_first_annotation()

    if int(annotation.get("id")) != 0:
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

    return vehicles


# ==========================================
# 4. 최대 겹침률 계산
# ==========================================

def find_best_overlap(slot_polygon, vehicles):

    best_slot_coverage = 0.0
    best_vehicle_coverage = 0.0

    for vehicle in vehicles:

        slot_coverage, vehicle_coverage = (
            calculate_overlap(
                slot_polygon,
                vehicle["polygon"]
            )
        )

        if slot_coverage > best_slot_coverage:

            best_slot_coverage = slot_coverage
            best_vehicle_coverage = vehicle_coverage

    return best_slot_coverage, best_vehicle_coverage


# ==========================================
# 5. 집중 검수 대상 추출
# ==========================================

def collect_review_targets(
    slots,
    vehicles,
    width,
    height
):

    targets = []

    for slot in slots:

        if not is_complete_slot(
            slot,
            width,
            height
        ):
            continue

        yolo_state = slot["state"].upper()

        matching_state = determine_occupancy(
            slot["polygon"],
            vehicles
        )

        if matching_state == "UNKNOWN":

            reason = "ambiguous_overlap"

        elif yolo_state != matching_state:

            reason = "disagreement"

        else:

            continue

        slot_coverage, vehicle_coverage = (
            find_best_overlap(
                slot["polygon"],
                vehicles
            )
        )

        targets.append({
            "slot": slot,
            "yolo_state": yolo_state,
            "matching_state": matching_state,
            "reason": reason,
            "slot_coverage": slot_coverage,
            "vehicle_coverage": vehicle_coverage
        })

    # 불일치 주차면을 먼저 검수
    targets.sort(
        key=lambda target: (
            target["reason"] != "disagreement",
            target["slot"]["id"]
        )
    )

    return targets


# ==========================================
# 6. 검수 결과 저장
# ==========================================

def save_reviews(reviews):

    data = {
        "frame_id": 0,
        "review_count": len(reviews),
        "reviews": reviews
    }

    temp_path = OUTPUT_PATH.with_suffix(".tmp")

    with temp_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )

    temp_path.replace(OUTPUT_PATH)

    print(f"검수 결과 저장: {OUTPUT_PATH}")


# ==========================================
# 7. 기존 검수 결과 복구
# ==========================================

def load_reviews():

    if not OUTPUT_PATH.exists():
        return {}

    data = load_json(OUTPUT_PATH)

    if data.get("frame_id") != 0:
        raise RuntimeError("검수 프레임 번호 불일치")

    return data["reviews"]


# ==========================================
# 8. Polygon 그리기
# ==========================================

def draw_polygon(
    image,
    polygon,
    offset_x,
    offset_y,
    color,
    thickness=3
):

    points = np.array(
        polygon,
        dtype=np.float32
    )

    points -= np.array(
        [offset_x, offset_y],
        dtype=np.float32
    )

    points = np.rint(points).astype(np.int32)

    cv2.polylines(
        image,
        [points],
        True,
        color,
        thickness
    )


# ==========================================
# 9. 검수 화면 생성
# ==========================================

def create_preview(
    image,
    target,
    vehicles,
    previous_slots,
    reviews,
    index,
    total,
    show_vehicles,
    show_previous
):

    slot = target["slot"]

    slot_id = slot["id"]

    polygon = np.array(
        slot["polygon"],
        dtype=np.float32
    )

    height, width = image.shape[:2]

    # 주차면 주변 영역 Crop
    x1 = max(
        0,
        int(np.floor(polygon[:, 0].min())) - PADDING
    )

    y1 = max(
        0,
        int(np.floor(polygon[:, 1].min())) - PADDING
    )

    x2 = min(
        width,
        int(np.ceil(polygon[:, 0].max())) + PADDING
    )

    y2 = min(
        height,
        int(np.ceil(polygon[:, 1].max())) + PADDING
    )

    preview = image[y1:y2, x1:x2].copy()

    # 기존 차량 영역 표시
    if show_vehicles:

        for vehicle in vehicles:

            draw_polygon(
                preview,
                vehicle["polygon"],
                x1,
                y1,
                VEHICLE_COLOR,
                2
            )

    # 최초 자동 탐지 주차면 표시
    if show_previous:

        previous = slot.get("previous_polygon")

        if previous is None:

            previous = previous_slots.get(slot_id)

        if previous is not None:

            draw_polygon(
                preview,
                previous,
                x1,
                y1,
                PREVIOUS_COLOR,
                2
            )

    # 현재 주차면 표시
    draw_polygon(
        preview,
        polygon,
        x1,
        y1,
        SLOT_COLOR,
        3
    )

    # 화면 확대
    scale = min(
        900 / preview.shape[1],
        540 / preview.shape[0],
        3.0
    )

    preview = cv2.resize(
        preview,
        None,
        fx=scale,
        fy=scale
    )

    # 정보 표시 영역 생성
    canvas = np.zeros(
        (760, 1000, 3),
        dtype=np.uint8
    )

    preview_height, preview_width = (
        preview.shape[:2]
    )

    offset_x = (
        canvas.shape[1] - preview_width
    ) // 2

    offset_y = 40

    canvas[
        offset_y:offset_y + preview_height,
        offset_x:offset_x + preview_width
    ] = preview

    review_state = reviews.get(
        str(slot_id),
        {}
    ).get("review_state", "NOT REVIEWED")

    lines = [
        (
            f"Slot ID: {slot_id} "
            f"| {index + 1}/{total} "
            f"| {target['reason']}"
        ),
        (
            f"YOLO: {target['yolo_state']} "
            f"| Matching: {target['matching_state']}"
        ),
        (
            f"Slot Coverage: "
            f"{target['slot_coverage']:.1%} "
            f"| Vehicle Coverage: "
            f"{target['vehicle_coverage']:.1%}"
        ),
        (
            f"Human Review: {review_state} "
            f"| Reviewed: {len(reviews)}"
        ),
        (
            "A/D: Prev/Next | V: Vehicle "
            "| P: Previous | E/O/U: Review"
        ),
        (
            "R: Reset | S: Save | Q: Save & Quit"
        )
    ]

    for line_index, text in enumerate(lines):

        cv2.putText(
            canvas,
            text,
            (20, 600 + line_index * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return canvas


# ==========================================
# 10. 메인 실행
# ==========================================

def main():

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise RuntimeError("이미지 로딩 실패")

    height, width = image.shape[:2]

    data = load_json(ANNOTATION_PATH)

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

    previous_slots = {}

    if PROPOSAL_PATH.exists():

        proposals = load_json(PROPOSAL_PATH)

        previous_slots = {
            slot["id"]: slot["polygon"]
            for slot in proposals["parking_slots"]
        }

    vehicles = load_vehicles()

    targets = collect_review_targets(
        slots,
        vehicles,
        width,
        height
    )

    reasons = Counter(
        target["reason"]
        for target in targets
    )

    print("=" * 60)
    print("Parking Slot Matching Review")
    print("=" * 60)

    print(f"전체 주차면: {len(slots)}")
    print(f"불일치: {reasons['disagreement']}")
    print(f"모호한 겹침: {reasons['ambiguous_overlap']}")
    print(f"전체 검수 대상: {len(targets)}")

    if not targets:
        print("검수 대상이 없습니다.")
        return

    reviews = load_reviews()

    # 아직 검수하지 않은 첫 번째 주차면부터 시작
    index = next(
        (
            i
            for i, target in enumerate(targets)
            if str(target["slot"]["id"]) not in reviews
        ),
        0
    )

    show_vehicles = True
    show_previous = False

    review_keys = {
        ord("e"): "EMPTY",
        ord("o"): "OCCUPIED",
        ord("u"): "UNKNOWN"
    }

    try:

        while True:

            target = targets[index]

            slot_id = str(
                target["slot"]["id"]
            )

            preview = create_preview(
                image,
                target,
                vehicles,
                previous_slots,
                reviews,
                index,
                len(targets),
                show_vehicles,
                show_previous
            )

            cv2.imshow(
                WINDOW_NAME,
                preview
            )

            key = cv2.waitKey(0) & 0xFF

            if key == ord("a"):

                index = max(0, index - 1)

            elif key == ord("d"):

                index = min(
                    len(targets) - 1,
                    index + 1
                )

            elif key == ord("v"):

                show_vehicles = not show_vehicles

            elif key == ord("p"):

                show_previous = not show_previous

            elif key in review_keys:

                reviews[slot_id] = {
                    "slot_id": int(slot_id),
                    "yolo_state": target["yolo_state"],
                    "matching_state": target["matching_state"],
                    "review_state": review_keys[key],
                    "reason": target["reason"],
                    "slot_coverage": target["slot_coverage"],
                    "vehicle_coverage": target["vehicle_coverage"]
                }

                print(
                    f"ID {slot_id}: "
                    f"{review_keys[key]}"
                )

                save_reviews(reviews)

                index = min(
                    len(targets) - 1,
                    index + 1
                )

            elif key == ord("r"):

                reviews.pop(slot_id, None)

                save_reviews(reviews)

                print(
                    f"ID {slot_id}: 검수 결과 취소"
                )

            elif key == ord("s"):

                save_reviews(reviews)

            elif key == ord("q"):

                save_reviews(reviews)

                break

    finally:

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()