from dataclasses import dataclass
import math

from domain.geometry.polygon import polygon_area
from vision.geometry.polygon_intersection import intersection_area
from domain.geometry.polygon import Polygon


@dataclass(frozen=True)
class CoverageResult:
    """주차면과 차량의 겹침 계산 결과."""

    intersection_area: float
    slot_coverage: float
    vehicle_coverage: float


def calculate_coverage(
    slot_polygon: Polygon,
    vehicle_polygon: Polygon
) -> CoverageResult:
    """주차면 및 차량의 겹침 비율을 계산한다."""

    intersection = intersection_area(
        slot_polygon,
        vehicle_polygon
    )

    slot_area = polygon_area(slot_polygon)
    vehicle_area = polygon_area(vehicle_polygon)

    if slot_area <= 0 or vehicle_area <= 0:
        raise ValueError("Polygon 면적은 0보다 커야 합니다.")

    limit = min(slot_area, vehicle_area)

    if intersection > limit:
        if not math.isclose(
            intersection,
            limit,
            rel_tol=1e-6,
            abs_tol=1e-6
        ):
            raise RuntimeError("교집합 면적이 원본 면적을 초과했습니다.")

        intersection = limit

    return CoverageResult(
        intersection_area=intersection,
        slot_coverage=intersection / slot_area,
        vehicle_coverage=intersection / vehicle_area
    )