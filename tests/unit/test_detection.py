
from dataclasses import FrozenInstanceError

import pytest

from vision.detectors.detection import Detection


# ==========================================
# 공통 테스트 데이터
# ==========================================

# 각 테스트에 자동차 탐지 결과를 제공하는 픽스처(fixture).
@pytest.fixture
def detection() -> Detection:
    return Detection(
        class_id=2,
        class_name="car",
        confidence=0.94,
        bbox=(100, 50, 300, 200)
    )


# ==========================================
# 정상 동작 테스트
# ==========================================

# 생성자에 전달한 탐지 정보가 각 필드에 저장되는지 확인한다.
def test_create_detection(detection):
    assert detection.class_id == 2
    assert detection.class_name == "car"
    assert detection.confidence == 0.94
    assert detection.bbox == (100, 50, 300, 200)


# 경계 상자(bounding box)의 시작 좌표와 끝 좌표를 축별로 평균 내어 중심을 확인한다.
def test_center(detection):
    assert detection.center == (200.0, 125.0)


# 끝 x 좌표에서 시작 x 좌표를 뺀 값이 너비인지 확인한다.
def test_width(detection):
    assert detection.width == 200


# 끝 y 좌표에서 시작 y 좌표를 뺀 값이 높이인지 확인한다.
def test_height(detection):
    assert detection.height == 150


# 너비와 높이를 곱한 값이 경계 상자의 면적인지 확인한다.
def test_area(detection):
    assert detection.area == 30000


# 별도로 생성한 객체도 필드 값이 같으면 동등한지 확인한다.
def test_equality(detection):
    other = Detection(
        class_id=2,
        class_name="car",
        confidence=0.94,
        bbox=(100, 50, 300, 200)
    )

    assert detection == other


# ==========================================
# class_id 검증
# ==========================================

# 문자열, 실수, 불리언(bool), None을 클래스 ID로 전달하면 TypeError가 발생하는지 확인한다.
@pytest.mark.parametrize("class_id", [
    "2",
    2.5,
    True,
    None
])
def test_invalid_class_id_type(class_id):
    with pytest.raises(TypeError):
        Detection(class_id, "car", 0.94, (100, 50, 300, 200))


# 음수 클래스 ID에서 ValueError가 발생하는지 확인한다.
def test_negative_class_id():
    with pytest.raises(ValueError):
        Detection(-1, "car", 0.94, (100, 50, 300, 200))


# ==========================================
# class_name 검증
# ==========================================

# 정수와 None을 클래스 이름으로 전달하면 TypeError가 발생하는지 확인한다.
@pytest.mark.parametrize("class_name", [
    123,
    None
])
def test_invalid_class_name_type(class_name):
    with pytest.raises(TypeError):
        Detection(2, class_name, 0.94, (100, 50, 300, 200))


# 빈 문자열과 공백만 있는 클래스 이름에서 ValueError가 발생하는지 확인한다.
@pytest.mark.parametrize("class_name", [
    "",
    "   ",
    "\t\n"
])
def test_empty_class_name(class_name):
    with pytest.raises(ValueError):
        Detection(2, class_name, 0.94, (100, 50, 300, 200))


# ==========================================
# confidence 검증
# ==========================================

# 문자열, 불리언, None을 신뢰도(confidence)로 전달하면 TypeError가 발생하는지 확인한다.
@pytest.mark.parametrize("confidence", [
    "0.94",
    True,
    None
])
def test_invalid_confidence_type(confidence):
    with pytest.raises(TypeError):
        Detection(2, "car", confidence, (100, 50, 300, 200))


# 범위 밖의 값, 무한대, NaN을 신뢰도로 전달하면 ValueError가 발생하는지 확인한다.
@pytest.mark.parametrize("confidence", [
    -0.1,
    1.1,
    float("inf"),
    float("-inf"),
    float("nan")
])
def test_invalid_confidence_value(confidence):
    with pytest.raises(ValueError):
        Detection(2, "car", confidence, (100, 50, 300, 200))


# 신뢰도 범위의 양 끝값인 0.0과 1.0이 허용되는지 확인한다.
@pytest.mark.parametrize("confidence", [
    0.0,
    1.0
])
def test_confidence_boundary(confidence):
    detection = Detection(
        2, "car", confidence, (100, 50, 300, 200)
    )

    assert detection.confidence == confidence


# ==========================================
# bbox 검증
# ==========================================

# 리스트와 None을 경계 상자로 전달하면 TypeError가 발생하는지 확인한다.
@pytest.mark.parametrize("bbox", [
    [100, 50, 300, 200],
    None
])
def test_invalid_bbox_type(bbox):
    with pytest.raises(TypeError):
        Detection(2, "car", 0.94, bbox)


# 경계 상자에 좌표가 네 개보다 적거나 많으면 ValueError가 발생하는지 확인한다.
@pytest.mark.parametrize("bbox", [
    (),
    (100, 50),
    (100, 50, 300, 200, 500)
])
def test_invalid_bbox_length(bbox):
    with pytest.raises(ValueError):
        Detection(2, "car", 0.94, bbox)


# 경계 상자 좌표에 문자열, None, 불리언이 들어가면 TypeError가 발생하는지 확인한다.
@pytest.mark.parametrize("bbox", [
    ("100", 50, 300, 200),
    (100, None, 300, 200),
    (True, 50, 300, 200)
])
def test_invalid_coordinate_type(bbox):
    with pytest.raises(TypeError):
        Detection(2, "car", 0.94, bbox)


# 경계 상자 좌표에 무한대나 NaN이 들어가면 ValueError가 발생하는지 확인한다.
@pytest.mark.parametrize("bbox", [
    (float("inf"), 50, 300, 200),
    (100, float("-inf"), 300, 200),
    (100, 50, float("nan"), 200)
])
def test_non_finite_coordinate(bbox):
    with pytest.raises(ValueError):
        Detection(2, "car", 0.94, bbox)


# 한 축이라도 시작 좌표가 끝 좌표 이상이면 ValueError가 발생하는지 확인한다.
@pytest.mark.parametrize("bbox", [
    (300, 50, 100, 200),
    (100, 200, 300, 50),
    (100, 50, 100, 200),
    (100, 50, 300, 50)
])
def test_invalid_bbox_order(bbox):
    with pytest.raises(ValueError):
        Detection(2, "car", 0.94, bbox)


# ==========================================
# 불변성 테스트
# ==========================================

# 불변 객체의 신뢰도를 변경하면 FrozenInstanceError가 발생하는지 확인한다.
def test_detection_immutable(detection):
    with pytest.raises(FrozenInstanceError):
        detection.confidence = 0.5


# ==========================================
# polygon 검증
# ==========================================


# 마름모를 이루는 네 꼭짓점이다.
VALID_POLYGON = (
    (50.0, 0.0),
    (100.0, 50.0),
    (50.0, 100.0),
    (0.0, 50.0)
)

# 꼭짓점 좌표의 축별 최솟값과 최댓값으로 만든 수평 경계 상자다.
VALID_BBOX = (0.0, 0.0, 100.0, 100.0)


# 기본 꼭짓점과 경계 상자로 객체를 생성하며, 테스트에 따라 입력을 바꿀 수 있다.
def make_polygon_detection(
    polygon=VALID_POLYGON,
    bbox=VALID_BBOX
) -> Detection:
    """polygon 테스트용 Detection 객체를 생성한다."""

    return Detection(
        class_id=10,
        class_name="small vehicle",
        confidence=0.95,
        bbox=bbox,
        polygon=polygon
    )


# 꼭짓점을 생략하면 회전 여부는 False, 꼭짓점과 다각형 면적은 None인지 확인한다.
def test_polygon_default_none():
    detection = Detection(
        class_id=2,
        class_name="car",
        confidence=0.95,
        bbox=VALID_BBOX
    )

    assert detection.polygon is None
    assert detection.is_oriented is False
    assert detection.polygon_area is None


# 유효한 꼭짓점이 저장되고 회전 경계 상자로 표시되는지 확인한다.
def test_valid_polygon():
    detection = make_polygon_detection()

    assert detection.polygon == VALID_POLYGON
    assert detection.is_oriented is True


# 마름모의 면적이 5000.0인지 부동소수점 근사 비교로 확인한다.
def test_polygon_area():
    detection = make_polygon_detection()

    assert detection.polygon_area == pytest.approx(5000.0)


# 꼭짓점이 있어도 면적, 너비, 높이, 중심은 수평 경계 상자 기준인지 확인한다.
def test_bbox_area_unchanged():
    detection = make_polygon_detection()

    assert detection.area == 10000.0
    assert detection.width == 100.0
    assert detection.height == 100.0
    assert detection.center == (50.0, 50.0)


# 꼭짓점 순서를 뒤집어도 다각형 면적이 같은지 확인한다.
@pytest.mark.parametrize("polygon", [
    VALID_POLYGON,
    VALID_POLYGON[::-1]
])
def test_polygon_direction(polygon):
    detection = make_polygon_detection(
        polygon=polygon
    )

    assert detection.polygon_area == pytest.approx(5000.0)


# 꼭짓점 모음을 리스트로 전달하면 TypeError가 발생하는지 확인한다.
def test_invalid_polygon_type():
    with pytest.raises(TypeError):
        make_polygon_detection(
            polygon=list(VALID_POLYGON)
        )


# 꼭짓점이 네 개보다 적거나 많으면 ValueError가 발생하는지 확인한다.
@pytest.mark.parametrize("polygon", [
    (),
    VALID_POLYGON[:3],
    VALID_POLYGON + ((25.0, 25.0),)
])
def test_invalid_polygon_length(polygon):
    with pytest.raises(ValueError):
        make_polygon_detection(polygon=polygon)


# 꼭짓점 하나를 리스트로 전달하면 TypeError가 발생하는지 확인한다.
def test_invalid_polygon_point_type():
    polygon = (
        [50.0, 0.0],
        (100.0, 50.0),
        (50.0, 100.0),
        (0.0, 50.0)
    )

    with pytest.raises(TypeError):
        make_polygon_detection(polygon=polygon)


# 꼭짓점에 y 좌표가 빠져 있으면 ValueError가 발생하는지 확인한다.
def test_invalid_polygon_point_length():
    polygon = (
        (50.0,),
        (100.0, 50.0),
        (50.0, 100.0),
        (0.0, 50.0)
    )

    with pytest.raises(ValueError):
        make_polygon_detection(polygon=polygon)


# 꼭짓점 좌표에 문자열, None, 불리언이 들어가면 TypeError가 발생하는지 확인한다.
@pytest.mark.parametrize("coordinate", [
    "50",
    None,
    True
])
def test_invalid_polygon_coordinate_type(coordinate):
    polygon = (
        (coordinate, 0.0),
        (100.0, 50.0),
        (50.0, 100.0),
        (0.0, 50.0)
    )

    with pytest.raises(TypeError):
        make_polygon_detection(polygon=polygon)


# 꼭짓점 좌표에 NaN이나 무한대가 들어가면 ValueError가 발생하는지 확인한다.
@pytest.mark.parametrize("coordinate", [
    float("nan"),
    float("inf"),
    float("-inf")
])
def test_non_finite_polygon_coordinate(coordinate):
    polygon = (
        (coordinate, 0.0),
        (100.0, 50.0),
        (50.0, 100.0),
        (0.0, 50.0)
    )

    with pytest.raises(ValueError):
        make_polygon_detection(polygon=polygon)


# 같은 꼭짓점이 두 번 등장하면 ValueError가 발생하는지 확인한다.
def test_duplicate_polygon_points():
    polygon = (
        (50.0, 0.0),
        (100.0, 50.0),
        (50.0, 100.0),
        (50.0, 0.0)
    )

    with pytest.raises(ValueError):
        make_polygon_detection(polygon=polygon)


# 꼭짓점을 연결한 변이 서로 교차하면 ValueError가 발생하는지 확인한다.
def test_self_intersecting_polygon():
    polygon = (
        (50.0, 0.0),
        (50.0, 100.0),
        (100.0, 50.0),
        (0.0, 50.0)
    )

    with pytest.raises(ValueError):
        make_polygon_detection(polygon=polygon)


# 경계 상자가 꼭짓점 범위와 일치해도 오목 사각형이면 ValueError가 발생하는지 확인한다.
def test_concave_polygon():
    polygon = (
        (50.0, 0.0),
        (100.0, 50.0),
        (50.0, 25.0),
        (0.0, 50.0)
    )

    with pytest.raises(ValueError):
        make_polygon_detection(
            polygon=polygon,
            bbox=(0.0, 0.0, 100.0, 50.0)
        )


# 꼭짓점 네 개가 한 직선 위에 있으면 ValueError가 발생하는지 확인한다.
def test_collinear_polygon():
    polygon = (
        (0.0, 0.0),
        (25.0, 25.0),
        (50.0, 50.0),
        (100.0, 100.0)
    )

    with pytest.raises(ValueError):
        make_polygon_detection(polygon=polygon)


# 경계 상자의 오른쪽 경계가 꼭짓점의 최대 x 좌표와 다르면 ValueError가 발생하는지 확인한다.
def test_polygon_bbox_mismatch():
    with pytest.raises(ValueError):
        make_polygon_detection(
            bbox=(0.0, 0.0, 120.0, 100.0)
        )


# 오른쪽 경계의 차이가 허용 오차 이내이면 객체가 생성되는지 확인한다.
def test_polygon_bbox_float_tolerance():
    detection = make_polygon_detection(
        bbox=(0.0, 0.0, 100.00001, 100.0)
    )

    assert detection.is_oriented is True


# 불변 객체의 꼭짓점 필드를 변경하면 FrozenInstanceError가 발생하는지 확인한다.
def test_polygon_immutable():
    detection = make_polygon_detection()

    with pytest.raises(FrozenInstanceError):
        detection.polygon = None

# 회전 직사각형의 면적(20)과 이를 감싸는 수평 경계 상자의 면적(49)을 각각 확인한다.
def test_rotated_rectangle_area():
    detection = make_polygon_detection(
        polygon=(
            (2.0, 0.0),
            (7.0, 5.0),
            (5.0, 7.0),
            (0.0, 2.0)
        ),
        bbox=(0.0, 0.0, 7.0, 7.0)
    )

    assert detection.area == 49.0
    assert detection.polygon_area == pytest.approx(20.0)