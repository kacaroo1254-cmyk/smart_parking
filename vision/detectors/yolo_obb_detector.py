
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

        # 신뢰도 검증
        self._validate_confidence(confidence)

        # 설정값 저장
        self._model_path = Path(model_path)
        self._confidence = float(confidence)
        self._device = device

        # 모델 파일 검증
        if not self._model_path.is_file():
            raise FileNotFoundError(
                f"모델 파일을 찾을 수 없습니다: {self._model_path}"
            )

        # YOLO 모델 로딩
        try:
            self._model = YOLO(str(self._model_path))

        except Exception as e:
            raise RuntimeError(
                f"YOLO 모델을 로딩할 수 없습니다: {self._model_path}"
            ) from e

        # 모델 종류 검증
        if self._model.task != "obb":
            raise ValueError("OBB 모델이 아닙니다.")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """프레임에서 차량을 탐지하고 탐지 결과를 반환한다."""

        # ==========================================
        # 입력 프레임 검증
        # ==========================================

        self._validate_frame(frame)

        # ==========================================
        # 모델 추론
        # ==========================================

        try:
            results = self._model.predict(
                source=frame,
                conf=self._confidence,
                device=self._device,
                verbose=False
            )

        except Exception as e:
            raise RuntimeError(
                "YOLO OBB 객체 탐지에 실패했습니다."
            ) from e

        # ==========================================
        # 탐지 결과 검증
        # ==========================================

        if len(results) != 1:
            raise RuntimeError(
                "예상하지 못한 탐지 결과입니다."
            )

        result = results[0]

        if result.obb is None:
            raise RuntimeError(
                "OBB 탐지 결과를 가져올 수 없습니다."
            )

        # ==========================================
        # 탐지 데이터 추출
        # ==========================================

        coordinates = result.obb.xyxy.cpu().tolist()

        polygons = result.obb.xyxyxyxy.cpu().tolist()

        confidences = result.obb.conf.cpu().tolist()

        class_ids = result.obb.cls.cpu().tolist()

        # ==========================================
        # 데이터 개수 검증
        # ==========================================

        if not (
                len(coordinates)
                == len(polygons)
                == len(confidences)
                == len(class_ids)
        ):
            raise RuntimeError(
                "OBB 탐지 데이터의 개수가 일치하지 않습니다."
            )

        detections: list[Detection] = []

        # ==========================================
        # Detection 객체 변환
        # ==========================================

        for xyxy, points, confidence, class_id in zip(
                coordinates,
                polygons,
                confidences,
                class_ids
        ):

            class_id = int(class_id)

            class_name = result.names[class_id]

            if class_name not in self.VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = map(float, xyxy)

            polygon = tuple(
                (float(x), float(y))
                for x, y in points
            )

            detection = Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=float(confidence),
                bbox=(x1, y1, x2, y2),
                polygon=polygon
            )

            detections.append(detection)

        return detections

