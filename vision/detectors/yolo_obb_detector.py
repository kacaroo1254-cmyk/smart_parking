
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from .base import BaseDetector
from .detection import Detection


class YoloOBBDetector(BaseDetector):
    """OBB 모델을 이용하여 차량을 탐지하는 클래스."""

    VEHICLE_CLASSES = frozenset({
        "small vehicle",
        "large vehicle"
    })

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.25,
        device: str | None = None
    ) -> None:

        if type(confidence) not in (int, float):
            raise TypeError("confidence는 숫자여야 합니다.")

        if not 0.0 < confidence <= 1.0:
            raise ValueError(
                "confidence는 0.0 초과 1.0 이하여야 합니다."
            )

        self._model = YOLO(str(model_path))

        if self._model.task != "obb":
            raise ValueError("OBB 모델이 아닙니다.")

        self._confidence = confidence
        self._device = device

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """프레임에서 차량을 탐지하고 탐지 결과를 반환한다."""

        if not isinstance(frame, np.ndarray):
            raise TypeError("frame은 numpy 배열이어야 합니다.")

        if frame.size == 0:
            raise ValueError("frame은 비어 있을 수 없습니다.")

        results = self._model.predict(
            source=frame,
            conf=self._confidence,
            device=self._device,
            verbose=False
        )

        detections: list[Detection] = []

        for result in results:
            if result.obb is None:
                continue

            coordinates = result.obb.xyxy.cpu().tolist()
            confidences = result.obb.conf.cpu().tolist()
            class_ids = result.obb.cls.cpu().tolist()

            for xyxy, confidence, class_id in zip(
                coordinates,
                confidences,
                class_ids
            ):
                class_id = int(class_id)
                class_name = result.names[class_id]

                if class_name not in self.VEHICLE_CLASSES:
                    continue

                x1, y1, x2, y2 = map(float, xyxy)

                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(confidence),
                    bbox=(x1, y1, x2, y2)
                )

                detections.append(detection)

        return detections
