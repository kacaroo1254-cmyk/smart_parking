
from pathlib import Path
from math import isfinite, isclose

import pytest

from vision.sources.camera import Camera, FrameKind
from vision.detectors.detection import Detection
from vision.detectors.yolo_obb_detector import YoloOBBDetector


ROOT_DIR = Path(__file__).resolve().parents[2]

VIDEO_PATH = ROOT_DIR / "videos" / "parking.mp4"
MODEL_PATH = ROOT_DIR / "models" / "yolo26n-obb.pt"

CONFIDENCE = 0.25
FRAME_COUNT = 10

VEHICLE_CLASSES = {
    "small vehicle",
    "large vehicle"
}


@pytest.fixture(scope="module")
def detector():
    """실제 YOLO OBB 모델을 사용하는 탐지기를 생성한다."""

    assert MODEL_PATH.is_file(), f"모델 파일 없음: {MODEL_PATH}"

    return YoloOBBDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        device="cpu"
    )


@pytest.fixture
def camera():
    """실제 주차장 영상을 읽는 Camera 객체를 생성한다."""

    assert VIDEO_PATH.is_file(), f"영상 파일 없음: {VIDEO_PATH}"

    camera = Camera(str(VIDEO_PATH))

    try:
        camera.open()

        assert camera.is_opened()

        yield camera

    finally:
        camera.close()

        assert not camera.is_opened()



def validate_detections(detections):
    """탐지 결과 및 OBB 회전 좌표의 유효성을 검증한다."""

    assert isinstance(detections, list)

    for detection in detections:

        # ==========================================
        # 탐지 결과 기본 검증
        # ==========================================

        assert isinstance(detection, Detection)

        assert detection.class_name in VEHICLE_CLASSES

        assert CONFIDENCE <= detection.confidence <= 1.0

        # ==========================================
        # BBox 검증
        # ==========================================

        x1, y1, x2, y2 = detection.bbox

        assert all(
            isfinite(value)
            for value in detection.bbox
        )

        assert x1 < x2
        assert y1 < y2

        assert detection.width > 0
        assert detection.height > 0
        assert detection.area > 0

        cx, cy = detection.center

        assert x1 < cx < x2
        assert y1 < cy < y2

        # ==========================================
        # OBB Polygon 검증 (신규 추가)
        # ==========================================

        assert detection.polygon is not None
        assert detection.is_oriented is True

        assert len(detection.polygon) == 4

        assert all(
            isfinite(value)
            for point in detection.polygon
            for value in point
        )

        # ==========================================
        # Polygon 면적 검증 (신규 추가)
        # ==========================================

        assert detection.polygon_area is not None
        assert detection.polygon_area > 0

        assert (
            detection.polygon_area <= detection.area
            or isclose(
                detection.polygon_area,
                detection.area,
                rel_tol=1e-6,
                abs_tol=1e-4
            )
        )



def test_single_frame_detection(camera, detector):
    """단일 프레임의 차량 탐지를 검증한다."""

    frame_read = camera.read()

    assert frame_read.kind == FrameKind.FRAME
    assert frame_read.frame is not None

    detections = detector.detect(frame_read.frame)

    validate_detections(detections)

    assert len(detections) > 0, "차량이 탐지되지 않았습니다."

    print(f"\n단일 프레임 차량 탐지 수: {len(detections)}")


def test_multiple_frame_detection(camera, detector):
    """연속 프레임의 차량 탐지를 검증한다."""

    processed_frames = 0
    total_detections = 0

    for _ in range(FRAME_COUNT):

        frame_read = camera.read()

        assert frame_read.kind == FrameKind.FRAME
        assert frame_read.frame is not None

        detections = detector.detect(frame_read.frame)

        validate_detections(detections)

        processed_frames += 1
        total_detections += len(detections)

        print(
            f"\nFrame {processed_frames}: "
            f"{len(detections)}대 탐지"
        )

    assert processed_frames == FRAME_COUNT

    assert total_detections > 0, "차량이 탐지되지 않았습니다."

    print(f"\n처리 프레임 수: {processed_frames}")
    print(f"누적 차량 탐지 건수: {total_detections}")
    print(f"평균 탐지 수: {total_detections / processed_frames:.2f}")
