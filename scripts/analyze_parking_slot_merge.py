import json
from collections import Counter

from scripts.merge_parking_slot_observations import (
    BASE_PATH,
    OBSERVATIONS_PATH,
    REFERENCE_PATH,
    MIN_CONFIDENCE,
    MIN_COVERAGE,
    MIN_GROWTH,
    MAX_OTHER_OVERLAP,
    MIN_AGREEMENT_IOU,
    polygon_area,
    intersection_area,
    calculate_iou
)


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

    # 2. 전체 관측 데이터 로딩
    with OBSERVATIONS_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        observations = json.load(file)["observations"]

    # 3. 보완 후보 필터링
    candidates = [
        item
        for item in observations
        if (
                item["confidence"] >= MIN_CONFIDENCE
                and item["source_frame"] != REFERENCE_PATH.name
        )
    ]

    statistics = Counter()
    source_counts = Counter()

    # 4. 기존 경계 주차면 분석
    for slot in slots:

        if "image_boundary" not in slot["review_reasons"]:
            continue

        statistics["boundary_slots"] += 1

        if slot["review_status"] == "reviewed":

            statistics["reviewed_skipped"] += 1
            continue

        statistics["repair_targets"] += 1

        old_polygon = slot["polygon"]
        old_area = polygon_area(old_polygon)

        if old_area <= 0:
            continue

        growth_passed = []
        coverage_passed = []
        conflict_passed = []

        # 5. 면적 증가 조건 검사
        for candidate in candidates:

            new_polygon = candidate["polygon"]
            new_area = polygon_area(new_polygon)

            if new_area >= old_area * MIN_GROWTH:
                growth_passed.append(candidate)

        if growth_passed:
            statistics["growth_passed"] += 1

        # 6. 기존 영역 포함률 검사
        max_coverage = 0.0

        for candidate in growth_passed:

            coverage = intersection_area(
                old_polygon,
                candidate["polygon"]
            ) / old_area

            max_coverage = max(
                max_coverage,
                coverage
            )

            if coverage >= MIN_COVERAGE:
                coverage_passed.append(candidate)

        if coverage_passed:
            statistics["coverage_passed"] += 1

        print(
            f"ID {slot['id']} | "
            f"Max Coverage: {max_coverage:.3f}"
        )

        # 7. 다른 주차면과 충돌 검사
        for candidate in coverage_passed:

            new_polygon = candidate["polygon"]
            new_area = polygon_area(new_polygon)

            conflict = False

            for other in slots:

                if other["id"] == slot["id"]:
                    continue

                other_polygon = other["polygon"]

                min_area = min(
                    new_area,
                    polygon_area(other_polygon)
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
                conflict_passed.append(candidate)

        if conflict_passed:
            statistics["conflict_passed"] += 1

            for candidate in conflict_passed:
                source_counts[
                    candidate["source_frame"]
                ] += 1

        # 8. 여러 프레임의 관측 일치 검사
        agreement_passed = False

        for candidate in conflict_passed:

            for other in conflict_passed:

                if (
                    candidate["source_frame"]
                    == other["source_frame"]
                ):
                    continue

                iou = calculate_iou(
                    candidate["polygon"],
                    other["polygon"]
                )

                if iou >= MIN_AGREEMENT_IOU:

                    agreement_passed = True
                    break

            if agreement_passed:
                break

        if agreement_passed:
            statistics["agreement_passed"] += 1

        # 9. 주차면별 분석 결과 출력
        print(
            f"ID: {slot['id']:3} | "
            f"Growth: {len(growth_passed):3} | "
            f"Coverage: {len(coverage_passed):3} | "
            f"Conflict: {len(conflict_passed):3} | "
            f"Agreement: {agreement_passed}"
        )

    # 10. 단계별 통과 주차면 수 출력
    print("=" * 60)
    print("Parking Slot Merge Diagnosis")
    print("=" * 60)

    keys = [
        "boundary_slots",
        "reviewed_skipped",
        "repair_targets",
        "growth_passed",
        "coverage_passed",
        "conflict_passed",
        "agreement_passed"
    ]

    for key in keys:
        print(f"{key:25}: {statistics[key]}")

    print("Source counts:", dict(source_counts))


if __name__ == "__main__":
    main()