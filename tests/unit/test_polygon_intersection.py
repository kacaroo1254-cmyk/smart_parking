import pytest

from vision.geometry.polygon_intersection import intersection_area


@pytest.fixture
def slot_polygon():
    return (
        (0, 0),
        (100, 0),
        (100, 100),
        (0, 100)
    )


@pytest.mark.parametrize(
    "vehicle_polygon, expected",
    [
        # 부분 겹침
        (((50, 50), (150, 50), (150, 150), (50, 150)), 2500.0),

        # 겹침 없음
        (((150, 0), (200, 0), (200, 50), (150, 50)), 0.0),

        # 완전 포함
        (((20, 20), (60, 20), (60, 60), (20, 60)), 1600.0),

        # 변 접촉
        (((100, 0), (150, 0), (150, 50), (100, 50)), 0.0),

        # 꼭짓점 접촉
        (((100, 100), (150, 100), (150, 150), (100, 150)), 0.0),

        # 동일한 영역
        (((0, 0), (100, 0), (100, 100), (0, 100)), 10000.0),
    ]
)
def test_intersection_area(
    slot_polygon,
    vehicle_polygon,
    expected
):
    result = intersection_area(
        slot_polygon,
        vehicle_polygon
    )

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "invalid_polygon",
    [
        # 오목 다각형
        ((0, 0), (100, 0), (100, 100), (50, 50), (0, 100)),

        # 자기 교차
        ((0, 0), (100, 100), (0, 100), (80, 0)),

        # 면적이 0인 다각형
        ((0, 0), (50, 0), (100, 0)),
    ]
)
def test_invalid_polygon(slot_polygon, invalid_polygon):
    with pytest.raises(ValueError):
        intersection_area(
            slot_polygon,
            invalid_polygon
        )


def test_rotated_polygon_intersection(slot_polygon):
    rotated_polygon = (
        (50, 0),
        (100, 50),
        (50, 100),
        (0, 50)
    )

    assert intersection_area(
        slot_polygon,
        rotated_polygon
    ) == pytest.approx(5000.0)


def test_intersection_area_symmetry(slot_polygon):
    vehicle_polygon = (
        (50, 50),
        (150, 50),
        (150, 150),
        (50, 150)
    )

    assert intersection_area(
        slot_polygon,
        vehicle_polygon
    ) == pytest.approx(
        intersection_area(vehicle_polygon, slot_polygon)
    )