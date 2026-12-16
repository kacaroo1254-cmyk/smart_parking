
from abc import ABC, abstractmethod

import numpy as np

from .detection import Detection


class BaseDetector(ABC):
    """객체 탐지기의 공통 계약을 정의하는 추상 클래스."""

    @staticmethod
    def _validate_confidence(confidence: float) -> None:
        """탐지 신뢰도의 유효성을 검증한다."""

        if type(confidence) not in (int, float):
            raise TypeError(
                "confidence는 숫자여야 합니다."
            )

        if not 0.0 < confidence <= 1.0:
            raise ValueError(
                "confidence는 0.0 초과 1.0 이하여야 합니다."
            )

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        """입력 영상 프레임의 유효성을 검증한다."""

        if not isinstance(frame, np.ndarray):
            raise TypeError(
                "frame은 NumPy 배열이어야 합니다."
            )

        if frame.size == 0:
            raise ValueError(
                "frame이 비어 있습니다."
            )

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                "frame은 3채널 컬러 영상이어야 합니다."
            )

        if frame.dtype != np.uint8:
            raise TypeError(
                "frame의 자료형은 uint8이어야 합니다."
            )

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """영상 프레임에서 객체를 탐지한다."""

        raise NotImplementedError
