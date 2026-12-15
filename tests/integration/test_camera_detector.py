
from pathlib import Path

import numpy as np
import pytest

from vision.sources.camera import Camera, FrameKind
from vision.detectors.detection import Detection
from vision.detectors.yolo_detector import YoloDetector


# ==========================================
# 테스트 환경 설정
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VIDEO_PATH = PROJECT_ROOT / "videos" / "parking.mp4"
MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n.pt"

CONFIDENCE = 0.25

VEHICLE_CLASSES = (
    "car",
    "motorcycle",
    "bus",
    "truck"
)

pytestmark = pytest.mark.integration


# ==========================================
# 공통 테스트 환경
# ==========================================

@pytest.fixture(scope="module")
def detector():
    """실제 YOLO 탐지기를 생성한다."""

    assert MODEL_PATH.is_file(), (
        f"모델 파일이 없습니다: {MODEL_PATH}"
    )

    return YoloDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        vehicle_classes=VEHICLE_CLASSES,
        device="cpu"
    )


@pytest.fixture
def camera():
    """실제 영상 입력 객체를 생성하고 자원을 관리한다."""

    assert VIDEO_PATH.is_file(), (
        f"영상 파일이 없습니다: {VIDEO_PATH}"
    )

    camera = Camera(VIDEO_PATH)

    try:
        camera.open()

        yield camera

    finally:
        camera.close()

        assert not camera.is_opened()


# ==========================================
# 탐지 결과 공통 검증 함수
# ==========================================

def validate_detections(
    frame: np.ndarray,
    detections: list[Detection]
) -> None:

    height, width = frame.shape[:2]

    assert isinstance(detections, list)

    for detection in detections:

        assert isinstance(detection, Detection)

        assert detection.class_name in VEHICLE_CLASSES

        assert CONFIDENCE <= detection.confidence <= 1.0

        x1, y1, x2, y2 = detection.bbox

        assert 0 <= x1 < x2 <= width
        assert 0 <= y1 < y2 <= height

        assert detection.width > 0
        assert detection.height > 0
        assert detection.area > 0


# ==========================================
# 단일 프레임 통합 테스트
# ==========================================

def test_single_frame_detection(camera, detector):

    assert camera.is_opened()

    result = camera.read()

    assert result.kind is FrameKind.FRAME
    assert result.frame is not None
    assert isinstance(result.frame, np.ndarray)

    detections = detector.detect(result.frame)

    validate_detections(
        result.frame,
        detections
    )


# ==========================================
# 연속 프레임 통합 테스트
# ==========================================

def test_multiple_frame_detection(camera, detector):

    processed_frames = 0

    for _ in range(10):

        result = camera.read()

        assert result.kind is FrameKind.FRAME
        assert result.frame is not None

        detections = detector.detect(result.frame)

        validate_detections(
            result.frame,
            detections
        )

        processed_frames += 1

    assert processed_frames == 10


# ==========================================
# Camera 자원 해제 통합 테스트
# ==========================================

def test_camera_resource_release(camera, detector):

    result = camera.read()

    assert result.kind is FrameKind.FRAME
    assert result.frame is not None

    detector.detect(result.frame)

    camera.close()

    assert not camera.is_opened()
