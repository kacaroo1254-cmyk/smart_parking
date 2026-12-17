
from unittest.mock import patch

import numpy as np
import pytest

from vision.detectors.detection import Detection
from vision.renderers.detection_renderer import DetectionRenderer


MODULE_PATH = "vision.renderers.detection_renderer"


# ==========================================
# 공통 테스트 데이터
# ==========================================

@pytest.fixture
def renderer() -> DetectionRenderer:
    """각 테스트에서 사용할 렌더러 객체를 생성한다."""

    return DetectionRenderer()


@pytest.fixture
def frame() -> np.ndarray:
    """실제 영상 대신 사용할 검은색 BGR 프레임을 생성한다."""

    return np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )


@pytest.fixture
def detection() -> Detection:
    """일반 YOLO 차량 탐지 결과를 생성한다."""

    return Detection(
        class_id=2,
        class_name="car",
        confidence=0.95,
        bbox=(100, 100, 200, 200)
    )


@pytest.fixture
def obb_detection() -> Detection:
    """회전 경계 상자를 가진 차량 탐지 결과를 생성한다."""

    return Detection(
        class_id=10,
        class_name="small vehicle",
        confidence=0.95,
        bbox=(100, 100, 200, 200),
        polygon=(
            (150, 100),
            (200, 150),
            (150, 200),
            (100, 150)
        )
    )


# ==========================================
# 경계 상자 출력 테스트
# ==========================================

def test_render_bbox(renderer, frame, detection):
    """일반 탐지 결과가 수평 사각형으로 출력되는지 검증한다."""

    # OpenCV 함수를 Mock으로 대체하여 호출 여부를 확인한다.
    with patch(f"{MODULE_PATH}.cv2.rectangle") as rectangle, \
         patch(f"{MODULE_PATH}.cv2.polylines") as polylines:

        renderer.render(frame, [detection])

        # 일반 탐지 결과는 rectangle을 한 번 호출해야 한다.
        rectangle.assert_called_once()

        # 회전 정보가 없으므로 polylines는 호출하지 않아야 한다.
        polylines.assert_not_called()


def test_render_polygon(renderer, frame, obb_detection):
    """OBB 탐지 결과가 회전 사각형으로 출력되는지 검증한다."""

    with patch(f"{MODULE_PATH}.cv2.rectangle") as rectangle, \
         patch(f"{MODULE_PATH}.cv2.polylines") as polylines:

        renderer.render(frame, [obb_detection])

        # 회전 정보가 있으므로 polylines를 호출해야 한다.
        polylines.assert_called_once()

        # 수평 사각형 출력 함수는 호출하지 않아야 한다.
        rectangle.assert_not_called()

        # polylines에 전달된 실제 꼭짓점 배열을 추출한다.
        points = polylines.call_args.args[1][0]

        # 기대하는 꼭짓점 배열을 생성한다.
        expected = np.array(
            obb_detection.polygon,
            dtype=np.int32
        )

        # 네 꼭짓점이 손실 없이 전달되었는지 비교한다.
        np.testing.assert_array_equal(
            points,
            expected
        )

        # 첫 번째 꼭짓점과 마지막 꼭짓점이 연결되는지 확인한다.
        assert polylines.call_args.kwargs["isClosed"] is True


def test_render_mixed_detections(
    renderer, frame, detection, obb_detection
):
    """일반 YOLO와 OBB 탐지 결과를 함께 출력할 수 있는지 검증한다."""

    with patch(f"{MODULE_PATH}.cv2.rectangle") as rectangle, \
         patch(f"{MODULE_PATH}.cv2.polylines") as polylines:

        # 서로 다른 형식의 탐지 결과를 동시에 전달한다.
        renderer.render(
            frame,
            [detection, obb_detection]
        )

        # 각 탐지 결과에 적합한 함수가 호출되어야 한다.
        rectangle.assert_called_once()
        polylines.assert_called_once()


# ==========================================
# 프레임 보존 테스트
# ==========================================

def test_original_frame_unchanged(
    renderer, frame, detection
):
    """시각화 과정에서 원본 프레임이 변경되지 않는지 검증한다."""

    # 시각화 전 원본 프레임의 상태를 저장한다.
    original = frame.copy()

    renderer.render(frame, [detection])

    # 시각화 이후에도 원본 데이터가 동일해야 한다.
    np.testing.assert_array_equal(frame, original)


def test_render_returns_new_frame(
    renderer, frame, detection
):
    """원본과 독립된 새로운 프레임을 반환하는지 검증한다."""

    output = renderer.render(frame, [detection])

    # 원본과 반환값이 서로 다른 객체인지 확인한다.
    assert output is not frame

    # 원본과 메모리를 공유하지 않는지 확인한다.
    assert not np.shares_memory(output, frame)

    # 영상의 크기와 자료형이 유지되어야 한다.
    assert output.shape == frame.shape
    assert output.dtype == frame.dtype

    # 실제 시각화로 인해 출력 영상은 변경되어야 한다.
    assert not np.array_equal(output, frame)


def test_render_empty_detections(renderer, frame):
    """탐지된 차량이 없어도 정상적으로 출력되는지 검증한다."""

    output = renderer.render(frame, [])

    # 탐지 결과가 없어도 정상적인 영상이 반환되어야 한다.
    assert isinstance(output, np.ndarray)
    assert output.shape == frame.shape


# ==========================================
# 탐지 정보 출력 테스트
# ==========================================

def test_draw_center(renderer, frame, detection):
    """차량의 중심 좌표가 올바르게 표시되는지 검증한다."""

    with patch(f"{MODULE_PATH}.cv2.circle") as circle:

        renderer.render(frame, [detection])

        # 중심점을 표시하는 함수가 호출되었는지 확인한다.
        circle.assert_called_once()

        # circle에 전달된 중심 좌표를 추출한다.
        center = circle.call_args.args[1]

        assert center == (150, 150)


def test_draw_detection_label(
    renderer, frame, detection
):
    """차량 클래스명과 신뢰도가 표시되는지 검증한다."""

    with patch(f"{MODULE_PATH}.cv2.putText") as put_text:

        renderer.render(frame, [detection])

        # putText에 전달된 모든 출력 문자열을 추출한다.
        labels = [
            call.args[1]
            for call in put_text.call_args_list
        ]

        # 개별 차량 정보와 전체 차량 수가 표시되어야 한다.
        assert "car 0.95" in labels
        assert "Vehicles: 1" in labels


def test_draw_fps(renderer, frame, detection):
    """전달받은 FPS 값이 화면에 표시되는지 검증한다."""

    with patch(f"{MODULE_PATH}.cv2.putText") as put_text:

        renderer.render(
            frame,
            [detection],
            fps=24.5
        )

        # 출력할 문자열 목록을 추출한다.
        labels = [
            call.args[1]
            for call in put_text.call_args_list
        ]

        # 차량 수와 FPS가 함께 표시되는지 확인한다.
        assert "Vehicles: 1 | FPS: 24.5" in labels


# ==========================================
# 입력 데이터 유효성 검증
# ==========================================

@pytest.mark.parametrize("invalid_frame", [
    None,
    [],
    "frame"
])
def test_invalid_frame_type(renderer, invalid_frame):
    """numpy 배열이 아닌 입력을 거부하는지 검증한다."""

    with pytest.raises(TypeError):
        renderer.render(invalid_frame, [])


def test_empty_frame(renderer):
    """비어 있는 영상 프레임을 거부하는지 검증한다."""

    empty = np.array([], dtype=np.uint8)

    with pytest.raises(ValueError):
        renderer.render(empty, [])


@pytest.mark.parametrize("shape", [
    (480, 640),
    (480, 640, 1),
    (480, 640, 4)
])
def test_invalid_frame_shape(renderer, shape):
    """BGR 3채널 영상이 아닌 입력을 거부하는지 검증한다."""

    invalid = np.zeros(
        shape,
        dtype=np.uint8
    )

    with pytest.raises(ValueError):
        renderer.render(invalid, [])


def test_invalid_frame_dtype(renderer):
    """uint8 자료형이 아닌 영상 입력을 거부하는지 검증한다."""

    invalid = np.zeros(
        (480, 640, 3),
        dtype=np.float32
    )

    with pytest.raises(ValueError):
        renderer.render(invalid, [])


def test_invalid_detections_type(renderer, frame):
    """탐지 결과가 리스트가 아닐 경우 예외가 발생하는지 검증한다."""

    with pytest.raises(TypeError):
        renderer.render(frame, None)


def test_invalid_detection_item(renderer, frame):
    """Detection 객체가 아닌 탐지 결과를 거부하는지 검증한다."""

    with pytest.raises(TypeError):
        renderer.render(frame, ["car"])


@pytest.mark.parametrize("fps", [
    -1.0,
    float("nan"),
    float("inf"),
    float("-inf")
])
def test_invalid_fps_value(renderer, frame, fps):
    """유효하지 않은 FPS 수치를 거부하는지 검증한다."""

    with pytest.raises(ValueError):
        renderer.render(frame, [], fps=fps)


@pytest.mark.parametrize("fps", [
    "30",
    True
])
def test_invalid_fps_type(renderer, frame, fps):
    """숫자가 아닌 FPS 자료형을 거부하는지 검증한다."""

    with pytest.raises(TypeError):
        renderer.render(frame, [], fps=fps)


def test_zero_fps(renderer, frame):
    """FPS의 최솟값인 0.0이 허용되는지 검증한다."""

    output = renderer.render(
        frame,
        [],
        fps=0.0
    )

    assert isinstance(output, np.ndarray)
