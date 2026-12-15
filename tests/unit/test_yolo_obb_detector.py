
from unittest.mock import MagicMock

import numpy as np
import pytest

from vision.detectors.detection import Detection
from vision.detectors.yolo_obb_detector import YoloOBBDetector


MODULE_PATH = "vision.detectors.yolo_obb_detector"


@pytest.fixture
def mock_model(monkeypatch):
    """실제 YOLO 모델을 대신할 Mock 객체를 생성한다."""

    model = MagicMock()
    model.task = "obb"

    monkeypatch.setattr(
        f"{MODULE_PATH}.YOLO",
        MagicMock(return_value=model)
    )

    return model


@pytest.fixture
def detector(mock_model):
    """테스트용 YoloOBBDetector 객체를 생성한다."""

    return YoloOBBDetector(
        model_path="models/test-obb.pt",
        confidence=0.25,
        device="cpu"
    )


@pytest.fixture
def frame():
    """테스트용 영상 프레임을 생성한다."""

    return np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )


def make_result(coordinates, confidences, class_ids):
    """테스트용 OBB 탐지 결과를 생성한다."""

    result = MagicMock()

    result.names = {
        0: "plane",
        9: "large vehicle",
        10: "small vehicle"
    }

    result.obb.xyxy.cpu.return_value.tolist.return_value = coordinates
    result.obb.conf.cpu.return_value.tolist.return_value = confidences
    result.obb.cls.cpu.return_value.tolist.return_value = class_ids

    return result


def test_initialize(detector, mock_model):
    assert detector._model is mock_model
    assert detector._confidence == 0.25
    assert detector._device == "cpu"


def test_invalid_model_task(mock_model):
    mock_model.task = "detect"

    with pytest.raises(ValueError):
        YoloOBBDetector("models/test.pt")


@pytest.mark.parametrize("confidence", [
    None,
    "0.25",
    True
])
def test_invalid_confidence_type(mock_model, confidence):

    with pytest.raises(TypeError):
        YoloOBBDetector(
            "models/test-obb.pt",
            confidence=confidence
        )


@pytest.mark.parametrize("confidence", [
    -0.1,
    0.0,
    1.1,
    float("nan"),
    float("inf")
])
def test_invalid_confidence_range(mock_model, confidence):

    with pytest.raises(ValueError):
        YoloOBBDetector(
            "models/test-obb.pt",
            confidence=confidence
        )


@pytest.mark.parametrize("invalid_frame", [
    None,
    [],
    "frame"
])
def test_invalid_frame_type(detector, invalid_frame):

    with pytest.raises(TypeError):
        detector.detect(invalid_frame)


def test_empty_frame(detector):

    empty_frame = np.array([])

    with pytest.raises(ValueError):
        detector.detect(empty_frame)


def test_detect_vehicle(detector, mock_model, frame):

    result = make_result(
        coordinates=[[10.0, 20.0, 100.0, 200.0]],
        confidences=[0.86],
        class_ids=[10]
    )

    mock_model.predict.return_value = [result]

    detections = detector.detect(frame)

    assert len(detections) == 1
    assert isinstance(detections[0], Detection)

    assert detections[0].class_id == 10
    assert detections[0].class_name == "small vehicle"
    assert detections[0].confidence == pytest.approx(0.86)
    assert detections[0].bbox == (10.0, 20.0, 100.0, 200.0)


def test_filter_non_vehicle(detector, mock_model, frame):

    result = make_result(
        coordinates=[
            [10.0, 20.0, 100.0, 200.0],
            [120.0, 30.0, 240.0, 200.0],
            [300.0, 40.0, 500.0, 300.0]
        ],
        confidences=[0.86, 0.85, 0.90],
        class_ids=[10, 9, 0]
    )

    mock_model.predict.return_value = [result]

    detections = detector.detect(frame)

    assert len(detections) == 2

    assert [d.class_name for d in detections] == [
        "small vehicle",
        "large vehicle"
    ]


def test_no_detections(detector, mock_model, frame):

    result = make_result(
        coordinates=[],
        confidences=[],
        class_ids=[]
    )

    mock_model.predict.return_value = [result]

    assert detector.detect(frame) == []


def test_no_obb_result(detector, mock_model, frame):

    result = MagicMock()
    result.obb = None

    mock_model.predict.return_value = [result]

    assert detector.detect(frame) == []


def test_float_coordinate_precision(
    detector,
    mock_model,
    frame
):

    result = make_result(
        coordinates=[[10.25, 20.75, 100.5, 200.25]],
        confidences=[0.86],
        class_ids=[10]
    )

    mock_model.predict.return_value = [result]

    detections = detector.detect(frame)

    assert detections[0].bbox == (
        10.25,
        20.75,
        100.5,
        200.25
    )

    assert all(
        type(value) is float
        for value in detections[0].bbox
    )


def test_predict_arguments(detector, mock_model, frame):

    mock_model.predict.return_value = []

    detector.detect(frame)

    mock_model.predict.assert_called_once_with(
        source=frame,
        conf=0.25,
        device="cpu",
        verbose=False
    )
