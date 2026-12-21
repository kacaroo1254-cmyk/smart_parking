from dataclasses import dataclass


@dataclass(frozen=True)
class OccupancyConfig:
    """주차면 점유 판정에 사용하는 설정 객체."""

    min_slot_coverage: float = 0.22
    min_vehicle_coverage: float = 0.60
    min_small_vehicle_coverage: float = 0.15
    ambiguous_coverage: float = 0.20

    def __post_init__(self) -> None:
        """임계값의 유효성을 검증한다."""

        thresholds = {
            "min_slot_coverage": self.min_slot_coverage,
            "min_vehicle_coverage": self.min_vehicle_coverage,
            "min_small_vehicle_coverage": self.min_small_vehicle_coverage,
            "ambiguous_coverage": self.ambiguous_coverage
        }

        for name, value in thresholds.items():
            self._validate_threshold(name, value)

        if self.min_small_vehicle_coverage > self.min_slot_coverage:
            raise ValueError(
                "작은 차량 점유 기준은 일반 점유 기준보다 클 수 없습니다."
            )

        if self.ambiguous_coverage >= self.min_slot_coverage:
            raise ValueError(
                "모호한 점유 기준은 일반 점유 기준보다 작아야 합니다."
            )

    @staticmethod
    def _validate_threshold(name: str, value: float) -> None:
        """개별 임계값을 검증한다."""

        if type(value) not in (int, float):
            raise TypeError(f"{name}은 숫자이어야 합니다.")

        if not 0 < value <= 1:
            raise ValueError(
                f"{name}은 0보다 크고 1 이하여야 합니다."
            )