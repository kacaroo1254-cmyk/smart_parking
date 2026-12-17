
from unittest.mock import Mock, patch

import numpy as np
import pytest

from vision.detectors.base import BaseDetector
from vision.detectors.detection import Detection
from vision.detectors.yolo_detector import YoloDetector


# ==========================================
# 공통 테스트 환경
# ==========================================

@pytest.fixture
def model_path(tmp_path):
    """임시 모델 파일을 생성한다."""

    path = tmp_path / "test_model.pt"
    path.touch()

    return path


@pytest.fixture
def mock_model():
    """실제 YOLO 모델을 대체하는 모의 객체."""

    model = Mock()

    model.task = "detect"

    model.names = {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck"
    }

    return model


@pytest.fixture
def mock_yolo(mock_model):
    """YoloDetector 내부에서 사용하는 YOLO 클래스를 대체한다."""

    with patch(
        "vision.detectors.yolo_detector.YOLO",
        return_value=mock_model
    ) as mocked:

        yield mocked


@pytest.fixture
def detector(model_path, mock_yolo):
    """테스트용 YoloDetector 객체."""

    return YoloDetector(model_path)


@pytest.fixture
def frame():
    """테스트용 BGR 영상 프레임."""

    return np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )


# ==========================================
# 탐지 결과 생성 보조 함수
# ==========================================

def make_box(class_id, confidence, bbox):
    """YOLO Box와 유사한 모의 객체를 생성한다."""

    box = Mock()

    box.cls = np.array([class_id], dtype=np.float32)
    box.conf = np.array([confidence], dtype=np.float32)
    box.xyxy = np.array([bbox], dtype=np.float32)

    return box


def make_result(mock_model, boxes):
    """YOLO Results와 유사한 모의 객체를 생성한다."""

    result = Mock()

    result.names = mock_model.names
    result.boxes = boxes

    return result


# ==========================================
# 모델 초기화 테스트
# ==========================================

def test_initialize_detector(
    detector, model_path, mock_yolo
):
    assert isinstance(detector, BaseDetector)

    mock_yolo.assert_called_once_with(str(model_path))


def test_model_file_not_found(tmp_path, mock_yolo):
    path = tmp_path / "not_found.pt"

    with pytest.raises(FileNotFoundError):
        YoloDetector(path)

    mock_yolo.assert_not_called()


def test_model_loading_failure(model_path, mock_yolo):
    mock_yolo.side_effect = RuntimeError("Loading failed")

    with pytest.raises(RuntimeError, match="로딩"):
        YoloDetector(model_path)


def test_invalid_model_task(
    model_path, mock_yolo, mock_model
):
    mock_model.task = "classify"

    with pytest.raises(ValueError, match="객체 탐지용"):
        YoloDetector(model_path)


# ==========================================
# confidence 검증
# ==========================================

@pytest.mark.parametrize("confidence", [
    "0.25",
    True,
    None
])
def test_invalid_confidence_type(
    model_path, mock_yolo, confidence
):
    with pytest.raises(TypeError):
        YoloDetector(model_path, confidence=confidence)

    mock_yolo.assert_not_called()


@pytest.mark.parametrize("confidence", [
    0.0,
    -0.1,
    1.1,
    float("nan"),
    float("inf"),
    float("-inf")
])
def test_invalid_confidence_value(
    model_path, mock_yolo, confidence
):
    with pytest.raises(ValueError):
        YoloDetector(model_path, confidence=confidence)

    mock_yolo.assert_not_called()


@pytest.mark.parametrize("confidence", [1e-6, 1.0])
def test_confidence_boundary(
    model_path, mock_yolo, mock_model, frame, confidence
):
    detector = YoloDetector(
        model_path,
        confidence=confidence
    )

    mock_model.predict.return_value = [
        make_result(mock_model, [])
    ]

    detector.detect(frame)

    assert (
        mock_model.predict.call_args.kwargs["conf"]
        == confidence
    )


# ==========================================
# vehicle_classes 검증
# ==========================================

@pytest.mark.parametrize("vehicle_classes", [
    ["car", "truck"],
    "car",
    None
])
def test_invalid_vehicle_classes_type(
    model_path, mock_yolo, vehicle_classes
):
    with pytest.raises(TypeError):
        YoloDetector(
            model_path,
            vehicle_classes=vehicle_classes
        )


def test_empty_vehicle_classes(model_path, mock_yolo):
    with pytest.raises(ValueError):
        YoloDetector(model_path, vehicle_classes=())


@pytest.mark.parametrize("vehicle_classes", [
    (123,),
    (None,)
])
def test_invalid_class_name_type(
    model_path, mock_yolo, vehicle_classes
):
    with pytest.raises(TypeError):
        YoloDetector(
            model_path,
            vehicle_classes=vehicle_classes
        )


@pytest.mark.parametrize("vehicle_classes", [
    ("",),
    ("   ",)
])
def test_empty_class_name(
    model_path, mock_yolo, vehicle_classes
):
    with pytest.raises(ValueError):
        YoloDetector(
            model_path,
            vehicle_classes=vehicle_classes
        )


def test_unknown_vehicle_class(model_path, mock_yolo):
    with pytest.raises(ValueError, match="존재하지 않는"):
        YoloDetector(
            model_path,
            vehicle_classes=("airplane",)
        )


def test_custom_vehicle_classes(
    model_path, mock_yolo, mock_model, frame
):
    detector = YoloDetector(
        model_path,
        vehicle_classes=("car", "truck")
    )

    mock_model.predict.return_value = [
        make_result(mock_model, [])
    ]

    detector.detect(frame)

    assert (
        mock_model.predict.call_args.kwargs["classes"]
        == [2, 7]
    )


# ==========================================
# 입력 프레임 검증
# ==========================================

@pytest.mark.parametrize("invalid_frame", [
    None,
    [],
    "frame"
])
def test_invalid_frame_type(
    detector, mock_model, invalid_frame
):
    with pytest.raises(TypeError):
        detector.detect(invalid_frame)

    mock_model.predict.assert_not_called()


def test_empty_frame(detector, mock_model):
    frame = np.empty((0, 0, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        detector.detect(frame)

    mock_model.predict.assert_not_called()


@pytest.mark.parametrize("shape", [
    (480, 640),
    (480, 640, 1),
    (480, 640, 4)
])
def test_invalid_frame_channels(
    detector, mock_model, shape
):
    frame = np.zeros(shape, dtype=np.uint8)

    with pytest.raises(ValueError):
        detector.detect(frame)

    mock_model.predict.assert_not_called()


@pytest.mark.parametrize("dtype", [
    np.float32,
    np.int32
])
def test_invalid_frame_dtype(
    detector, mock_model, dtype
):
    frame = np.zeros((480, 640, 3), dtype=dtype)

    with pytest.raises(TypeError):
        detector.detect(frame)

    mock_model.predict.assert_not_called()


# ==========================================
# 모델 호출 검증
# ==========================================

def test_predict_arguments(
    model_path, mock_yolo, mock_model, frame
):
    detector = YoloDetector(
        model_path,
        confidence=0.5,
        vehicle_classes=("car", "truck"),
        device="cpu"
    )

    mock_model.predict.return_value = [
        make_result(mock_model, [])
    ]

    detector.detect(frame)

    mock_model.predict.assert_called_once()

    kwargs = mock_model.predict.call_args.kwargs

    assert kwargs["source"] is frame
    assert kwargs["conf"] == 0.5
    assert kwargs["classes"] == [2, 7]
    assert kwargs["device"] == "cpu"
    assert kwargs["verbose"] is False


# ==========================================
# 탐지 결과 변환 검증
# ==========================================

def test_detect_single_vehicle(
    detector, mock_model, frame
):
    box = make_box(
        2, 0.94, (100, 50, 300, 200)
    )

    mock_model.predict.return_value = [
        make_result(mock_model, [box])
    ]

    detections = detector.detect(frame)

    assert isinstance(detections, list)
    assert len(detections) == 1

    detection = detections[0]

    assert isinstance(detection, Detection)
    assert detection.class_id == 2
    assert detection.class_name == "car"
    assert detection.confidence == pytest.approx(0.94)
    assert detection.bbox == (100.0, 50.0, 300.0, 200.0)

    assert type(detection.class_id) is int
    assert type(detection.confidence) is float
    assert all(type(x) is float for x in detection.bbox)


def test_detect_multiple_vehicles(
    detector, mock_model, frame
):
    boxes = [
        make_box(2, 0.94, (10, 20, 100, 150)),
        make_box(7, 0.89, (200, 100, 400, 300)),
        make_box(3, 0.81, (450, 50, 500, 150))
    ]

    mock_model.predict.return_value = [
        make_result(mock_model, boxes)
    ]

    detections = detector.detect(frame)

    assert len(detections) == 3

    assert [d.class_name for d in detections] == [
        "car",
        "truck",
        "motorcycle"
    ]


def test_detect_no_vehicles(
    detector, mock_model, frame
):
    mock_model.predict.return_value = [
        make_result(mock_model, [])
    ]

    assert detector.detect(frame) == []


# ==========================================
# 탐지 실패 및 예외 처리
# ==========================================

def test_predict_failure(
    detector, mock_model, frame
):
    mock_model.predict.side_effect = RuntimeError(
        "Inference failed"
    )

    with pytest.raises(RuntimeError, match="객체 탐지"):
        detector.detect(frame)


@pytest.mark.parametrize("result_count", [0, 2])
def test_invalid_result_count(
    detector, mock_model, frame, result_count
):
    mock_model.predict.return_value = [
        make_result(mock_model, [])
        for _ in range(result_count)
    ]

    with pytest.raises(RuntimeError, match="탐지 결과"):
        detector.detect(frame)


def test_missing_boxes(detector, mock_model, frame):
    mock_model.predict.return_value = [
        make_result(mock_model, None)
    ]

    with pytest.raises(RuntimeError, match="가져올 수"):
        detector.detect(frame)


@pytest.mark.parametrize("bbox", [
    (-10, 50, 300, 200),
    (100, -10, 300, 200),
    (100, 50, 700, 200),
    (100, 50, 300, 500),
    (300, 50, 100, 200),
    (100, 200, 300, 50),
    (100, 50, 100, 200),
    (100, 50, 300, 50),
    (float("nan"), 50, 300, 200)
])
def test_invalid_detection_bbox(
    detector, mock_model, frame, bbox
):
    box = make_box(2, 0.94, bbox)

    mock_model.predict.return_value = [
        make_result(mock_model, [box])
    ]

    with pytest.raises(ValueError, match="영상 범위"):
        detector.detect(frame)


# ==========================================
# 모델 재사용 검증
# ==========================================

def test_model_reuse(
    detector, mock_yolo, mock_model, frame
):
    mock_model.predict.return_value = [
        make_result(mock_model, [])
    ]

    for _ in range(5):
        detector.detect(frame)

    mock_yolo.assert_called_once()

    assert mock_model.predict.call_count == 5
