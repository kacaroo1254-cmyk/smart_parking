from dataclasses import FrozenInstanceError

import pytest

from config.occupancy_config import OccupancyConfig


# ==========================================
# 기본값 테스트
# ==========================================

def test_default_config():
    config = OccupancyConfig()

    assert config.min_slot_coverage == 0.22
    assert config.min_vehicle_coverage == 0.60
    assert config.min_small_vehicle_coverage == 0.15
    assert config.ambiguous_coverage == 0.20


# ==========================================
# 사용자 정의 설정 테스트
# ==========================================

def test_custom_config():
    config = OccupancyConfig(
        min_slot_coverage=0.35,
        min_vehicle_coverage=0.70,
        min_small_vehicle_coverage=0.15,
        ambiguous_coverage=0.10
    )

    assert config.min_slot_coverage == 0.35
    assert config.min_vehicle_coverage == 0.70
    assert config.min_small_vehicle_coverage == 0.15
    assert config.ambiguous_coverage == 0.10


# ==========================================
# 불변 객체 테스트
# ==========================================

def test_frozen_config():
    config = OccupancyConfig()

    with pytest.raises(FrozenInstanceError):
        config.min_slot_coverage = 0.5


# ==========================================
# 각 임계값의 유효성 테스트
# ==========================================

@pytest.mark.parametrize(
    "field",
    [
        "min_slot_coverage",
        "min_vehicle_coverage",
        "min_small_vehicle_coverage",
        "ambiguous_coverage",
    ]
)
@pytest.mark.parametrize(
    "value, expected_error",
    [
        (0.0, ValueError),
        (-0.1, ValueError),
        (1.1, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (True, TypeError),
        ("0.22", TypeError),
        (None, TypeError),
    ]
)
def test_invalid_threshold(field, value, expected_error):

    with pytest.raises(expected_error):
        OccupancyConfig(**{field: value})


# ==========================================
# 임계값 간 관계 검증
# ==========================================

def test_invalid_small_vehicle_coverage():

    with pytest.raises(ValueError):
        OccupancyConfig(
            min_slot_coverage=0.22,
            min_small_vehicle_coverage=0.30
        )


@pytest.mark.parametrize("value", [0.22, 0.30])
def test_invalid_ambiguous_coverage(value):

    with pytest.raises(ValueError):
        OccupancyConfig(
            min_slot_coverage=0.22,
            ambiguous_coverage=value
        )