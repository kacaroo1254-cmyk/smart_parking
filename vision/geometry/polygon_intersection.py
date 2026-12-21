import math

import cv2
import numpy as np

from domain.geometry.polygon import (
    Polygon,
    is_convex_polygon
)


def intersection_area(
    polygon_a: Polygon,
    polygon_b: Polygon
) -> float:
    """두 볼록 다각형의 교집합 면적을 계산한다."""

    if not is_convex_polygon(polygon_a):
        raise ValueError("polygon_a는 유효한 볼록 다각형이어야 합니다.")

    if not is_convex_polygon(polygon_b):
        raise ValueError("polygon_b는 유효한 볼록 다각형이어야 합니다.")

    points_a = np.asarray(polygon_a, dtype=np.float32)
    points_b = np.asarray(polygon_b, dtype=np.float32)

    area, _ = cv2.intersectConvexConvex(
        points_a,
        points_b,
        handleNested=True
    )

    if not math.isfinite(area) or area < 0:
        raise RuntimeError("교집합 면적 계산에 실패했습니다.")

    return float(area)