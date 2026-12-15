
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from vision.detectors.base import BaseDetector
from vision.detectors.detection import Detection


class YoloDetector(BaseDetector):
    """YOLO 모델을 이용해 영상에서 차량을 탐지한다."""

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.25,
        vehicle_classes: tuple[str, ...] = (
            "car",
            "motorcycle",
            "bus",
            "truck"
        ),
        device: str | None = None
    ) -> None:

        # 신뢰도 검증
        if type(confidence) not in (int, float):
            raise TypeError("confidence는 숫자여야 합니다.")

        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                "confidence는 0.0 이상 1.0 이하이어야 합니다."
            )

        # 탐지 대상 검증
        if not isinstance(vehicle_classes, tuple):
            raise TypeError("vehicle_classes는 튜플이어야 합니다.")

        if not vehicle_classes:
            raise ValueError("탐지 대상이 비어 있을 수 없습니다.")

        for name in vehicle_classes:
            if not isinstance(name, str):
                raise TypeError("클래스 이름은 문자열이어야 합니다.")

            if not name.strip():
                raise ValueError("클래스 이름은 비어 있을 수 없습니다.")

        # 설정값 저장
        self._model_path = Path(model_path)
        self._confidence = float(confidence)
        self._vehicle_classes = vehicle_classes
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

        if self._model.task != "detect":
            raise ValueError("객체 탐지용 YOLO 모델이 필요합니다.")

        # 모델의 클래스 이름과 번호 확인
        names = self._model.names

        missing_classes = set(self._vehicle_classes) - set(names.values())

        if missing_classes:
            raise ValueError(
                f"모델에 존재하지 않는 클래스: {sorted(missing_classes)}"
            )

        # 탐지 대상 클래스 번호 추출
        self._class_ids = [
            class_id
            for class_id, class_name in names.items()
            if class_name in self._vehicle_classes
        ]

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        """입력 영상 프레임의 유효성을 검증한다."""

        if not isinstance(frame, np.ndarray):
            raise TypeError("frame은 NumPy 배열이어야 합니다.")

        if frame.size == 0:
            raise ValueError("frame이 비어 있습니다.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame은 3채널 컬러 영상이어야 합니다.")

        if frame.dtype != np.uint8:
            raise TypeError("frame의 자료형은 uint8이어야 합니다.")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """영상 프레임에서 차량을 탐지하고 결과를 반환한다."""

        self._validate_frame(frame)

        try:
            results = self._model.predict(
                source=frame,
                conf=self._confidence,
                classes=self._class_ids,
                device=self._device,
                verbose=False
            )
        except Exception as e:
            raise RuntimeError("YOLO 객체 탐지에 실패했습니다.") from e

        if len(results) != 1:
            raise RuntimeError("예상하지 못한 탐지 결과입니다.")

        result = results[0]

        if result.boxes is None:
            raise RuntimeError("객체 탐지 결과를 가져올 수 없습니다.")

        detections: list[Detection] = []

        height, width = frame.shape[:2]

        for box in result.boxes:

            class_id = int(box.cls.item())
            class_name = result.names[class_id]
            confidence = float(box.conf.item())

            x1, y1, x2, y2 = map(
                float,
                box.xyxy[0].tolist()
            )

            # 영상 범위 검증
            if not (
                0 <= x1 < x2 <= width
                and 0 <= y1 < y2 <= height
            ):
                raise ValueError(
                    "탐지 좌표가 유효한 영상 범위를 벗어났습니다."
                )

            detection = Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox=(x1, y1, x2, y2)
            )

            detections.append(detection)

        return detections
