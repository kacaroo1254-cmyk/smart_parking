
from math import isfinite

import cv2
import numpy as np

from vision.detectors.detection import Detection


class DetectionRenderer:
    """객체 탐지 결과를 영상 위에 시각화하는 클래스."""

    def __init__(self) -> None:

        self._box_color = (0, 255, 0)
        self._center_color = (0, 255, 255)
        self._text_color = (255, 255, 255)

        self._thickness = 2
        self._font_scale = 0.5

    def render(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        fps: float | None = None
    ) -> np.ndarray:
        """탐지 결과를 그린 새로운 프레임을 반환한다."""

        if not isinstance(frame, np.ndarray):
            raise TypeError(
                "frame은 numpy 배열이어야 합니다."
            )

        if frame.size == 0:
            raise ValueError(
                "frame은 비어 있을 수 없습니다."
            )

        if (
            frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            raise ValueError(
                "frame은 uint8 BGR 영상이어야 합니다."
            )

        if not isinstance(detections, list):
            raise TypeError(
                "detections는 리스트여야 합니다."
            )

        if fps is not None:
            if type(fps) not in (int, float):
                raise TypeError("fps는 숫자여야 합니다.")

            if not isfinite(fps) or fps < 0:
                raise ValueError(
                    "fps는 유한한 0 이상의 값이어야 합니다."
                )

        output = frame.copy()

        for detection in detections:

            if not isinstance(detection, Detection):
                raise TypeError(
                    "Detection 객체가 필요합니다."
                )

            self._draw_detection(
                output,
                detection
            )

        self._draw_summary(
            output,
            len(detections),
            fps
        )

        return output

    def _draw_detection(
        self,
        frame: np.ndarray,
        detection: Detection
    ) -> None:
        """개별 객체의 경계 상자와 정보를 그린다."""

        x1, y1, x2, y2 = map(
            round,
            detection.bbox
        )

        cx, cy = map(
            round,
            detection.center
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            self._box_color,
            self._thickness
        )

        cv2.circle(
            frame,
            (cx, cy),
            3,
            self._center_color,
            -1
        )

        label = (
            f"{detection.class_name} "
            f"{detection.confidence:.2f}"
        )

        cv2.putText(
            frame,
            label,
            (max(0, x1), max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            self._font_scale,
            self._box_color,
            1,
            cv2.LINE_AA
        )

    def _draw_summary(
        self,
        frame: np.ndarray,
        count: int,
        fps: float | None
    ) -> None:
        """전체 차량 탐지 수와 FPS를 표시한다."""

        summary = f"Vehicles: {count}"

        if fps is not None:
            summary += f" | FPS: {fps:.1f}"

        cv2.putText(
            frame,
            summary,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            self._text_color,
            2,
            cv2.LINE_AA
        )
