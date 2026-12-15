from abc import ABC, abstractmethod

import numpy as np

from vision.detectors.detection import Detection


class BaseDetector(ABC):
    """객체 탐지기의 공통 규약을 정의하는 추상 클래스."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """영상 프레임에서 객체를 탐지하고 결과를 반환한다."""
        raise NotImplementedError