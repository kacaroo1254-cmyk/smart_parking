
from dataclasses import dataclass
from math import isfinite, isclose


Point = tuple[float, float]
BBox = tuple[float, float, float, float]
Polygon = tuple[Point, Point, Point, Point]


@dataclass(frozen=True)
class Detection:
    """객체 탐지 결과를 전달하는 불변 데이터 객체."""

    class_id: int
    class_name: str
    confidence: float
    bbox: BBox
    polygon: Polygon | None = None

    def __post_init__(self) -> None:
        """객체 생성 이후 데이터의 유효성을 검증한다."""

        if type(self.class_id) is not int:
            raise TypeError("class_id는 정수여야 합니다.")

        if self.class_id < 0:
            raise ValueError("class_id는 0 이상이어야 합니다.")

        if not isinstance(self.class_name, str):
            raise TypeError("class_name은 문자열이어야 합니다.")

        if not self.class_name.strip():
            raise ValueError("class_name은 비어 있을 수 없습니다.")

        if type(self.confidence) not in (int, float):
            raise TypeError("confidence는 숫자여야 합니다.")

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                "confidence는 0.0 이상 1.0 이하이어야 합니다."
            )

        if not isinstance(self.bbox, tuple):
            raise TypeError("bbox는 튜플이어야 합니다.")

        if len(self.bbox) != 4:
            raise ValueError("bbox는 4개의 좌표를 가져야 합니다.")

        for coordinate in self.bbox:

            if type(coordinate) not in (int, float):
                raise TypeError("bbox 좌표는 숫자여야 합니다.")

            if not isfinite(coordinate):
                raise ValueError(
                    "bbox 좌표는 유한한 값이어야 합니다."
                )

        x1, y1, x2, y2 = self.bbox

        if x1 >= x2 or y1 >= y2:
            raise ValueError(
                "bbox의 시작 좌표는 종료 좌표보다 작아야 합니다."
            )

        if self.polygon is not None:
            self._validate_polygon()

    def _validate_polygon(self) -> None:
        """회전 경계 상자의 유효성을 검증한다."""

        if not isinstance(self.polygon, tuple):
            raise TypeError("polygon은 튜플이어야 합니다.")

        if len(self.polygon) != 4:
            raise ValueError(
                "polygon은 4개의 꼭짓점을 가져야 합니다."
            )

        for point in self.polygon:

            if not isinstance(point, tuple):
                raise TypeError("꼭짓점은 튜플이어야 합니다.")

            if len(point) != 2:
                raise ValueError(
                    "꼭짓점은 x, y 좌표를 가져야 합니다."
                )

            for coordinate in point:

                if type(coordinate) not in (int, float):
                    raise TypeError(
                        "polygon 좌표는 숫자여야 합니다."
                    )

                if not isfinite(coordinate):
                    raise ValueError(
                        "polygon 좌표는 유한한 값이어야 합니다."
                    )

        if len(set(self.polygon)) != 4:
            raise ValueError(
                "polygon의 꼭짓점은 서로 달라야 합니다."
            )

        # 볼록 사각형 및 꼭짓점 순서 검증
        cross_products = []

        for i in range(4):

            ax, ay = self.polygon[i]
            bx, by = self.polygon[(i + 1) % 4]
            cx, cy = self.polygon[(i + 2) % 4]

            cross = (
                (bx - ax) * (cy - by)
                - (by - ay) * (cx - bx)
            )

            cross_products.append(cross)

        if not (
            all(c > 0 for c in cross_products)
            or all(c < 0 for c in cross_products)
        ):
            raise ValueError(
                "polygon은 순서대로 연결된 볼록 사각형이어야 합니다."
            )

        if self.polygon_area <= 0:
            raise ValueError(
                "polygon의 면적은 0보다 커야 합니다."
            )

        # bbox와 polygon의 일관성 검증
        xs = [point[0] for point in self.polygon]
        ys = [point[1] for point in self.polygon]

        expected_bbox = (
            min(xs),
            min(ys),
            max(xs),
            max(ys)
        )

        for actual, expected in zip(
            self.bbox,
            expected_bbox
        ):
            if not isclose(
                actual,
                expected,
                rel_tol=1e-6,
                abs_tol=1e-4
            ):
                raise ValueError(
                    "bbox와 polygon의 경계 좌표가 일치하지 않습니다."
                )

    @property
    def center(self) -> Point:
        """수평 경계 상자의 중심 좌표를 반환한다."""

        x1, y1, x2, y2 = self.bbox

        return (
            (x1 + x2) / 2,
            (y1 + y2) / 2
        )

    @property
    def width(self) -> float:
        """수평 경계 상자의 너비를 반환한다."""

        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        """수평 경계 상자의 높이를 반환한다."""

        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> float:
        """수평 경계 상자의 면적을 반환한다."""

        return self.width * self.height

    @property
    def is_oriented(self) -> bool:
        """회전 경계 상자의 존재 여부를 반환한다."""

        return self.polygon is not None

    @property
    def polygon_area(self) -> float | None:
        """회전 경계 상자의 면적을 반환한다."""

        if self.polygon is None:
            return None

        total = 0.0

        for i in range(4):

            x1, y1 = self.polygon[i]
            x2, y2 = self.polygon[(i + 1) % 4]

            total += x1 * y2 - x2 * y1

        return abs(total) / 2.0
