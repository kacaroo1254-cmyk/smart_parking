from dataclasses import dataclass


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

        if not isinstance(self.slot_id, str):
            raise TypeError("slot_id는 문자열이어야 합니다.")

        if not self.slot_id.strip():
            raise ValueError("slot_id는 비어 있을 수 없습니다.")

        if not isinstance(self.label, str):
            raise TypeError("label은 문자열이어야 합니다.")

        if not self.label.strip():
            raise ValueError("label은 비어 있을 수 없습니다.")