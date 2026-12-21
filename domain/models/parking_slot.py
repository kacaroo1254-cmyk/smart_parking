from dataclasses import dataclass

from domain.geometry.polygon import (
    Point,
    Polygon,
    polygon_area,
    has_self_intersection
)

Point = tuple[int, int]
Polygon = tuple[Point, ...]


@dataclass(frozen=True)
class ParkingSlot:
    """고정된 주차 공간을 표현하는 불변 데이터 객체."""

    slot_id: str
    polygon: Polygon
    label: str

    def __post_init__(self) -> None:
        """주차 공간 데이터의 유효성을 검증한다."""

        self._validate_slot_id()
        self._validate_label()
        self._validate_polygon()

    def _validate_slot_id(self) -> None:

        if not isinstance(self.slot_id, str):
            raise TypeError("slot_id는 문자열이어야 합니다.")

        if not self.slot_id.strip():
            raise ValueError("slot_id는 비어 있을 수 없습니다.")

    def _validate_label(self) -> None:

        if not isinstance(self.label, str):
            raise TypeError("label은 문자열이어야 합니다.")

        if not self.label.strip():
            raise ValueError("label은 비어 있을 수 없습니다.")

    def _validate_polygon(self) -> None:

        if not isinstance(self.polygon, tuple):
            raise TypeError("polygon은 튜플이어야 합니다.")

        if len(self.polygon) < 3:
            raise ValueError("꼭짓점은 최소 3개 이상이어야 합니다.")

        for point in self.polygon:

            if not isinstance(point, tuple):
                raise TypeError("꼭짓점은 튜플이어야 합니다.")

            if len(point) != 2:
                raise ValueError("꼭짓점은 x, y 좌표로 구성되어야 합니다.")

            x, y = point

            if type(x) is not int or type(y) is not int:
                raise TypeError("좌표는 정수이어야 합니다.")

            if x < 0 or y < 0:
                raise ValueError("좌표는 음수일 수 없습니다.")

        if len(set(self.polygon)) != len(self.polygon):
            raise ValueError("중복된 꼭짓점은 허용하지 않습니다.")

        if polygon_area(self.polygon) == 0:
            raise ValueError("polygon의 면적은 0보다 커야 합니다.")

        if has_self_intersection(self.polygon):
            raise ValueError("polygon의 자기 교차는 허용하지 않습니다.")
