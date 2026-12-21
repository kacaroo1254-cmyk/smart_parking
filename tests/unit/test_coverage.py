import pytest

from vision.geometry.coverage import (
    CoverageResult,
    calculate_coverage
)


@pytest.fixture
def slot_polygon():
    return (
        (0, 0),
        (100, 0),
        (100, 100),
        (0, 100)
    )


@pytest.mark.parametrize(
    "vehicle_polygon, intersection, slot_ratio, vehicle_ratio",
    [
        # 부분 겹침
        (
            ((50, 50), (150, 50), (150, 150), (50, 150)),
            2500.0, 0.25, 0.25
        ),

        # 겹침 없음
        (
            ((150, 0), (200, 0), (200, 50), (150, 50)),
            0.0, 0.0, 0.0
        ),

        # 작은 차량이 주차면에 완전히 포함
        (
            ((20, 20), (60, 20), (60, 60), (20, 60)),
            1600.0, 0.16, 1.0
        ),

        # 동일한 영역
        (
            ((0, 0), (100, 0), (100, 100), (0, 100)),
            10000.0, 1.0, 1.0
        ),

        # 차량이 주차면 전체를 포함
        (
            ((-50, -50), (150, -50), (150, 150), (-50, 150)),
            10000.0, 1.0, 0.25
        ),
    ]
)
def test_calculate_coverage(
    slot_polygon,
    vehicle_polygon,
    intersection,
    slot_ratio,
    vehicle_ratio
):
    result = calculate_coverage(
        slot_polygon,
        vehicle_polygon
    )

    assert isinstance(result, CoverageResult)

    assert result.intersection_area == pytest.approx(intersection)
    assert result.slot_coverage == pytest.approx(slot_ratio)
    assert result.vehicle_coverage == pytest.approx(vehicle_ratio)


def test_invalid_vehicle_polygon(slot_polygon):

    vehicle_polygon = (
        (0, 0),
        (50, 0),
        (100, 0)
    )

    with pytest.raises(ValueError):
        calculate_coverage(
            slot_polygon,
            vehicle_polygon
        )