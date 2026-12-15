
import numpy as np
import pytest

from vision.detectors.base import BaseDetector
from vision.detectors.detection import Detection


# ==========================================
# 테스트용 구현체
# ==========================================

class IncompleteDetector(BaseDetector):
    """추상 메서드를 구현하지 않은 탐지기."""

    pass


class StubDetector(BaseDetector):
    """미리 정해진 탐지 결과를 반환하는 테스트용 탐지기."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return [
            Detection(
                class_id=2,
                class_name="car",
                confidence=0.94,
                bbox=(10, 10, 50, 50)
            )
        ]


class EmptyDetector(BaseDetector):
    """탐지 결과가 없는 상황을 재현하는 탐지기."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return []


# ==========================================
# 공통 테스트 데이터
# ==========================================

@pytest.fixture
def frame() -> np.ndarray:
    return np.zeros((100, 100, 3), dtype=np.uint8)


# ==========================================
# 추상 클래스 테스트
# ==========================================

def test_base_detector_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BaseDetector()


def test_incomplete_detector_cannot_be_instantiated():
    with pytest.raises(TypeError):
        IncompleteDetector()


def test_concrete_detector_can_be_instantiated():
    detector = StubDetector()

    assert detector is not None


def test_detector_is_base_detector():
    detector = StubDetector()

    assert isinstance(detector, BaseDetector)


# ==========================================
# 공통 규약 사용 예시 테스트
# ==========================================

def test_detect_returns_detections(frame):
    detector = StubDetector()

    result = detector.detect(frame)

    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], Detection)
    assert result[0].class_name == "car"


def test_detect_returns_empty_list(frame):
    detector = EmptyDetector()

    result = detector.detect(frame)

    assert result == []


def test_detector_polymorphism(frame):
    detectors: list[BaseDetector] = [
        StubDetector(),
        EmptyDetector()
    ]

    results = [
        detector.detect(frame)
        for detector in detectors
    ]

    assert len(results[0]) == 1
    assert results[1] == []
