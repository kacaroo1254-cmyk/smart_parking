import pytest

from domain.models.parking_slot import ParkingSlot


def test_create_parking_slot():
    slot = ParkingSlot(
        slot_id="A-001",
        polygon=(
            (100, 100),
            (200, 100),
            (200, 300),
            (100, 300)
        ),
        label="A구역 1번"
    )

    assert slot.slot_id == "A-001"
    assert slot.label == "A구역 1번"
    assert len(slot.polygon) == 4

@pytest.mark.parametrize(
    "polygon, expected_error",
    [
        (None, TypeError),
        ([], TypeError),
        ((), ValueError),
        (((100, 100),), ValueError),
        (((100, 100), (200, 100)), ValueError),
        (((0, 0), (100, 0), (100,)), ValueError),
        (((0, 0), (100, 0), (100, "200")), TypeError),
        (((0, 0), (100, 0), (100, 2.5)), TypeError),
        (((0, 0), (100, 0), (-100, 100)), ValueError),
        (((0, 0), (100, 0), (0, 0)), ValueError),
    ]
)
def test_invalid_polygon(polygon, expected_error):
    with pytest.raises(expected_error):
        ParkingSlot(
            slot_id="A-001",
            polygon=polygon,
            label="A구역 1번"
        )


@pytest.mark.parametrize(
    "polygon",
    [
        ((0, 0), (100, 0), (200, 0)),
        ((0, 0), (0, 100), (0, 200)),
        ((0, 0), (100, 100), (200, 200)),
    ]
)
def test_zero_area_polygon(polygon):
    with pytest.raises(ValueError):
        ParkingSlot(
            slot_id="A-001",
            polygon=polygon,
            label="A구역 1번"
        )


@pytest.mark.parametrize(
    "polygon",
    [
        # 자기 교차, 면적은 0보다 큼
        ((0, 0), (6, 6), (0, 6), (4, 0)),

        # 꼭짓점이 다른 변 위에 위치
        ((0, 0), (6, 0), (6, 6), (3, 0), (0, 6)),

        # 인접한 변의 일부가 겹치는 경우
        ((0, 0), (6, 0), (3, 0), (3, 4), (0, 4)),
    ]
)
def test_self_intersecting_polygon(polygon):
    with pytest.raises(ValueError):
        ParkingSlot(
            slot_id="A-001",
            polygon=polygon,
            label="A구역 1번"
        )