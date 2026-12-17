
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
            device: str | None = None,
            imgsz: int | None = None
    ) -> None:

        # ==========================================
        # 탐지 설정값 유효성 검증
        # ==========================================

        # 신뢰도 임계값이 유효한 범위인지 확인한다.
        self._validate_confidence(confidence)

        # 추론 해상도가 유효한 설정값인지 확인한다.
        self._validate_imgsz(imgsz)

        # ==========================================
        # 탐지 설정값 저장
        # ==========================================

        self._model_path = Path(model_path)
        self._confidence = float(confidence)
        self._device = device

        # None이면 모델의 기존 추론 해상도 설정을 유지한다.
        self._imgsz = imgsz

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

            # ==========================================
            # 모델 추론 옵션 구성
            # ==========================================

            # 모든 추론에서 사용하는 기본 설정값을 구성한다.
            predict_options = {
                "source": frame,
                "conf": self._confidence,
                "device": self._device,
                "verbose": False
            }

            # 사용자가 추론 해상도를 지정한 경우에만
            # 모델의 기본 해상도 설정을 변경한다.
            if self._imgsz is not None:
                predict_options["imgsz"] = self._imgsz

            # 구성된 설정값을 전달하여 모델 추론을 수행한다.
            results = self._model.predict(
                **predict_options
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

    @staticmethod
    def _validate_imgsz(imgsz: int | None) -> None:
        """
        모델 추론 해상도 설정값의 유효성을 검증한다.

        Args:
            imgsz: 모델 추론에 사용할 목표 이미지 크기.
                   None이면 기존 모델 설정을 유지한다.

        Raises:
            TypeError: 정수가 아닌 값이 전달된 경우.
            ValueError: 0 이하의 값이 전달된 경우.
        """

        # None은 기존 모델 설정을 사용한다는 의미이므로 허용한다.
        if imgsz is None:
            return

        # bool을 포함하여 정수가 아닌 설정값을 거부한다.
        if type(imgsz) is not int:
            raise TypeError(
                "imgsz는 정수 또는 None이어야 합니다."
            )

        # 유효하지 않은 이미지 크기를 방지한다.
        if imgsz <= 0:
            raise ValueError(
                "imgsz는 0보다 커야 합니다."
            )