
from unittest.mock import MagicMock

import numpy as np
import pytest

from vision.detectors.detection import Detection
from vision.detectors.yolo_obb_detector import YoloOBBDetector


MODULE_PATH = "vision.detectors.yolo_obb_detector"


@pytest.fixture
def model_path(tmp_path):
    """테스트용 임시 모델 파일을 생성한다."""

    path = tmp_path / "test-obb.pt"
    path.touch()

    return path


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
def detector(mock_model, model_path):
    """테스트용 YoloOBBDetector 객체를 생성한다."""

    return YoloOBBDetector(
        model_path=model_path,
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


def make_result(coordinates, confidences, class_ids, polygons=None):
    """테스트용 OBB 탐지 결과를 생성한다."""

    result = MagicMock()

    result.names = {
        0: "plane",
        9: "large vehicle",
        10: "small vehicle"
    }

    if polygons is None:
        polygons = [
            [
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2]
            ]
            for x1, y1, x2, y2 in coordinates
        ]

    result.obb.xyxy.cpu.return_value.tolist.return_value = coordinates
    result.obb.xyxyxyxy.cpu.return_value.tolist.return_value = polygons
    result.obb.conf.cpu.return_value.tolist.return_value = confidences
    result.obb.cls.cpu.return_value.tolist.return_value = class_ids

    return result


def test_initialize(detector, mock_model):
    assert detector._model is mock_model
    assert detector._confidence == 0.25
    assert detector._device == "cpu"


def test_invalid_model_task(mock_model, model_path):

    mock_model.task = "detect"

    with pytest.raises(ValueError, match="OBB 모델"):
        YoloOBBDetector(model_path)


def test_model_file_not_found(tmp_path, monkeypatch):
    """존재하지 않는 모델 파일을 검증한다."""

    mock_yolo = MagicMock()

    monkeypatch.setattr(
        f"{MODULE_PATH}.YOLO",
        mock_yolo
    )

    path = tmp_path / "not_found.pt"

    with pytest.raises(FileNotFoundError):
        YoloOBBDetector(path)

    mock_yolo.assert_not_called()


def test_model_loading_failure(model_path, monkeypatch):
    """모델 로딩 실패 시 예외 처리를 검증한다."""

    mock_yolo = MagicMock(
        side_effect=RuntimeError("Loading failed")
    )

    monkeypatch.setattr(
        f"{MODULE_PATH}.YOLO",
        mock_yolo
    )

    with pytest.raises(RuntimeError, match="로딩"):
        YoloOBBDetector(model_path)

    mock_yolo.assert_called_once_with(str(model_path))


@pytest.mark.parametrize("confidence", [
    None,
    "0.25",
    True,
    False
])
def test_invalid_confidence_type(
    mock_model, model_path, confidence
):

    with pytest.raises(TypeError):
        YoloOBBDetector(
            model_path,
            confidence=confidence
        )


@pytest.mark.parametrize("confidence", [
    -0.1,
    0.0,
    1.1,
    float("nan"),
    float("inf"),
    float("-inf")
])
def test_invalid_confidence_range(
    mock_model, model_path, confidence
):

    with pytest.raises(ValueError):
        YoloOBBDetector(
            model_path,
            confidence=confidence
        )


@pytest.mark.parametrize("confidence", [
    1e-6,
    0.25,
    1.0
])
def test_confidence_boundary(
    model_path, mock_model, frame, confidence
):
    """유효한 신뢰도가 모델에 전달되는지 검증한다."""

    detector = YoloOBBDetector(
        model_path,
        confidence=confidence
    )

    mock_model.predict.return_value = [
        make_result(
            coordinates=[],
            confidences=[],
            class_ids=[]
        )
    ]

    detector.detect(frame)

    assert (
        mock_model.predict.call_args.kwargs["conf"]
        == confidence
    )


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

    empty_frame = np.array([])

    with pytest.raises(ValueError):
        detector.detect(empty_frame)

    mock_model.predict.assert_not_called()


@pytest.mark.parametrize("shape", [
    (480, 640),
    (480, 640, 1),
    (480, 640, 4)
])
def test_invalid_frame_shape(detector, mock_model, shape):
    """잘못된 영상 형태를 검증한다."""

    frame = np.zeros(
        shape,
        dtype=np.uint8
    )

    with pytest.raises(ValueError):
        detector.detect(frame)

    mock_model.predict.assert_not_called()


@pytest.mark.parametrize("dtype", [
    np.float32,
    np.float64,
    np.int32
])
def test_invalid_frame_dtype(detector, mock_model, dtype):
    """잘못된 영상 자료형을 검증한다."""

    frame = np.zeros(
        (480, 640, 3),
        dtype=dtype
    )

    with pytest.raises(TypeError):
        detector.detect(frame)

    mock_model.predict.assert_not_called()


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

    with pytest.raises(
        RuntimeError,
        match="가져올 수"
    ):
        detector.detect(frame)


def test_predict_failure(detector, mock_model, frame):
    """모델 추론 실패 시 예외 처리를 검증한다."""

    mock_model.predict.side_effect = RuntimeError(
        "Inference failed"
    )

    with pytest.raises(
        RuntimeError,
        match="객체 탐지"
    ):
        detector.detect(frame)


@pytest.mark.parametrize("result_count", [0, 2])
def test_invalid_result_count(
    detector, mock_model, frame, result_count
):
    """잘못된 탐지 결과 개수를 검증한다."""

    mock_model.predict.return_value = [
        make_result(
            coordinates=[],
            confidences=[],
            class_ids=[]
        )
        for _ in range(result_count)
    ]

    with pytest.raises(
        RuntimeError,
        match="탐지 결과"
    ):
        detector.detect(frame)


def test_mismatched_detection_data(
    detector, mock_model, frame
):
    """탐지 데이터의 개수 불일치를 검증한다."""

    result = make_result(
        coordinates=[
            [10.0, 20.0, 100.0, 200.0]
        ],
        confidences=[0.86],
        class_ids=[10],
        polygons=[]
    )

    mock_model.predict.return_value = [result]

    with pytest.raises(
        RuntimeError,
        match="개수가 일치하지"
    ):
        detector.detect(frame)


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

    mock_model.predict.return_value = [
        make_result(
            coordinates=[],
            confidences=[],
            class_ids=[]
        )
    ]

    detector.detect(frame)

    mock_model.predict.assert_called_once_with(
        source=frame,
        conf=0.25,
        device="cpu",
        verbose=False
    )


def test_detect_polygon(detector, mock_model, frame):
    """회전 경계 상자의 꼭짓점이 정상적으로 저장되는지 검증한다."""

    result = make_result(
        coordinates=[
            [10.0, 20.0, 100.0, 200.0]
        ],
        confidences=[0.86],
        class_ids=[10],
        polygons=[
            [
                [30.0, 20.0],
                [100.0, 30.0],
                [80.0, 200.0],
                [10.0, 190.0]
            ]
        ]
    )

    mock_model.predict.return_value = [result]

    detections = detector.detect(frame)

    assert len(detections) == 1

    detection = detections[0]

    assert detection.polygon == (
        (30.0, 20.0),
        (100.0, 30.0),
        (80.0, 200.0),
        (10.0, 190.0)
    )

    assert detection.is_oriented is True
    assert detection.polygon_area == pytest.approx(12100.0)