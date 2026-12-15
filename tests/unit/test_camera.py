from unittest.mock import patch

import cv2
import numpy as np
import pytest

from vision.sources.camera import Camera, FrameKind, FrameRead


def test_open_failed():
    # Arrange (준비)
    with patch("vision.sources.camera.cv2.VideoCapture") as mock_capture:
        mock_capture.return_value.isOpened.return_value = False

        camera = Camera("video/not_found.mp4")

        # Act & Assert (실행 및 검증)
        with pytest.raises(RuntimeError):
            camera.open()

def test_read_success():
    # Arrange (준비)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    with patch("vision.sources.camera.cv2.VideoCapture") as mock_capture:
        capture = mock_capture.return_value

        capture.isOpened.return_value = True
        capture.read.return_value = (True, frame)
        capture.get.return_value = 100.0

        camera = Camera("video/test.mp4")

        # Act (실행)
        camera.open()
        result = camera.read()

        # Assert (검증)
        assert isinstance(result, FrameRead)
        assert result.kind == FrameKind.FRAME
        assert result.frame is frame
        assert result.source_time_ms == 100.0

        camera.close()

def test_read_eof():
    # Arrange
    with patch("vision.sources.camera.cv2.VideoCapture") as mock_capture:
        capture = mock_capture.return_value

        capture.isOpened.return_value = True
        capture.read.return_value = (False, None)

        capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_COUNT: 100,
            cv2.CAP_PROP_POS_FRAMES: 100
        }.get(prop, 0)

        camera = Camera("videos/test.mp4")
        camera.open()

        # Act
        result = camera.read()

        # Assert
        assert result.kind == FrameKind.EOF
        assert result.frame is None
        assert result.source_time_ms is None

        camera.close()

def test_read_error():
    # Arrange
    with patch("vision.sources.camera.cv2.VideoCapture") as mock_capture:
        capture = mock_capture.return_value

        capture.isOpened.return_value = True
        capture.read.return_value = (False, None)

        capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_COUNT: 100,
            cv2.CAP_PROP_POS_FRAMES: 50
        }.get(prop, 0)

        camera = Camera("videos/test.mp4")
        camera.open()

        # Act
        result = camera.read()

        # Assert
        assert result.kind == FrameKind.ERROR
        assert result.frame is None
        assert result.source_time_ms is None

        camera.close()

def test_close_releases_capture():
    # Arrange
    with patch("vision.sources.camera.cv2.VideoCapture") as mock_capture:
        capture = mock_capture.return_value
        capture.isOpened.return_value = True

        camera = Camera("videos/test.mp4")
        camera.open()

        # Act
        camera.close()

        # Assert
        capture.release.assert_called_once()

def test_close_is_idempotent():
    # Arrange
    with patch("vision.sources.camera.cv2.VideoCapture") as mock_capture:
        capture = mock_capture.return_value
        capture.isOpened.return_value = True

        camera = Camera("videos/test.mp4")
        camera.open()

        # Act
        camera.close()
        camera.close()
        camera.close()

        # Assert
        capture.release.assert_called_once()

def test_close_before_open():
    # Arrange
    camera = Camera("videos/test.mp4")

    # Act
    camera.close()

    # Assert
    # 예외가 발생하지 않으면 테스트 통과

@pytest.mark.parametrize("current, total, expected", [
    (99, 100, FrameKind.ERROR),
    (100, 100, FrameKind.EOF),
    (101, 100, FrameKind.EOF),
    (0, 0, FrameKind.ERROR),
    (0, -1, FrameKind.ERROR)
])
def test_eof_boundary(current, total, expected):
    # Arrange
    with patch("vision.sources.camera.cv2.VideoCapture") as mock_capture:
        capture = mock_capture.return_value

        capture.isOpened.return_value = True
        capture.read.return_value = (False, None)

        capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_COUNT: total,
            cv2.CAP_PROP_POS_FRAMES: current
        }.get(prop, 0)

        camera = Camera("videos/test.mp4")
        camera.open()

        # Act
        result = camera.read()

        # Assert
        assert result.kind == expected

        camera.close()

def test_webcam_read_error():
    # Arrange
    with patch("vision.sources.camera.cv2.VideoCapture") as mock_capture:
        capture = mock_capture.return_value

        capture.isOpened.return_value = True
        capture.read.return_value = (False, None)
        capture.get.return_value = 100.0

        camera = Camera(0)
        camera.open()

        # Act
        result = camera.read()

        # Assert
        assert result.kind == FrameKind.ERROR
        assert result.frame is None
        assert result.source_time_ms is None

        camera.close()

@pytest.mark.parametrize("time_ms, expected", [
    (100.0, 100.0),
    (0.0, 0.0),
    (-1.0, None),
    (float("nan"), None),
    (float("inf"), None),
    (float("-inf"), None)
])
def test_source_time_validation(time_ms, expected):
    # Arrange
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    with patch("vision.sources.camera.cv2.VideoCapture") as mock_capture:
        capture = mock_capture.return_value

        capture.isOpened.return_value = True
        capture.read.return_value = (True, frame)
        capture.get.return_value = time_ms

        camera = Camera("videos/test.mp4")
        camera.open()

        # Act
        result = camera.read()

        # Assert
        assert result.kind == FrameKind.FRAME
        assert result.frame is frame
        assert result.source_time_ms == expected

        camera.close()

def test_read_before_open():
    # Arrange
    camera = Camera("videos/test.mp4")

    # Act
    result = camera.read()

    # Assert
    assert result.kind == FrameKind.ERROR
    assert result.frame is None
    assert result.source_time_ms is None

def test_read_cv2_exception():
    # Arrange
    with patch("vision.sources.camera.cv2.VideoCapture") as mock_capture:
        capture = mock_capture.return_value

        capture.isOpened.return_value = True
        capture.read.side_effect = cv2.error("Read failed")

        camera = Camera("videos/test.mp4")
        camera.open()

        # Act
        result = camera.read()

        # Assert
        assert result.kind == FrameKind.ERROR
        assert result.frame is None
        assert result.source_time_ms is None

        camera.close()

@pytest.mark.parametrize("frame", [
    None,
    np.empty((0, 0, 3), dtype=np.uint8)
])
def test_read_invalid_frame(frame):
    # Arrange
    with patch("vision.sources.camera.cv2.VideoCapture") as mock_capture:
        capture = mock_capture.return_value

        capture.isOpened.return_value = True
        capture.read.return_value = (True, frame)

        capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_COUNT: 100,
            cv2.CAP_PROP_POS_FRAMES: 50
        }.get(prop, 0)

        camera = Camera("videos/test.mp4")
        camera.open()

        # Act
        result = camera.read()

        # Assert
        assert result.kind == FrameKind.ERROR
        assert result.frame is None
        assert result.source_time_ms is None

        camera.close()