"""OBB 탐지 설정별 비교 화면을 생성하고 검수하는 도구."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from scripts.benchmark_obb import FrameSampler
from vision.detectors.yolo_obb_detector import YoloOBBDetector
from vision.renderers.detection_renderer import DetectionRenderer

# ==========================================
# 실험 환경 설정
# ==========================================
BASE_DIR = Path(__file__).resolve().parents[1]
VIDEO_PATH = BASE_DIR / "videos" / "parking.mp4"
MODEL_PATH = BASE_DIR / "models" / "yolo26n-obb.pt"
DEVICE = "cpu"
CONFIDENCES = (0.25, 0.20, 0.16, 0.10)
FIXED_CONFIDENCE = 0.16
IMAGE_SIZES = (640, 1024, 1280, 1600)
FRAME_COUNT = 30
FRAME_INTERVAL = 10
DISPLAY_WIDTH = 640
WINDOW_NAME = "Smart Parking - OBB Comparison"
SAVE_DIR = BASE_DIR / "data" / "comparisons"


class OBBComparator:
    """동일한 원본 프레임을 네 가지 설정으로 탐지하고 비교 화면을 생성한다."""

    def __init__(
        self,
        model_path: str | Path,
        confidences: tuple[float, ...] = CONFIDENCES,
        device: str | None = DEVICE,
        *,
        mode: str = "confidence",
        image_sizes: tuple[int, ...] = IMAGE_SIZES,
        fixed_confidence: float = FIXED_CONFIDENCE
    ) -> None:
        """실험 모드에 맞는 탐지기 네 개와 공통 렌더러를 초기화한다."""
        if mode not in ("confidence", "imgsz"):
            raise ValueError("지원하지 않는 비교 모드입니다.")

        self._mode = mode
        self._model_path = Path(model_path)
        self._device = device
        self._confidences = tuple(confidences)
        self._fixed_confidence = fixed_confidence

        # 모드에 따라 변경할 변수만 선택하고 나머지 조건은 고정한다.
        settings = tuple(confidences) if mode == "confidence" else tuple(image_sizes)
        if len(settings) != 4 or len(set(settings)) != 4:
            raise ValueError("서로 다른 비교 설정이 4개 필요합니다.")

        self._settings = settings
        self._renderer = DetectionRenderer()
        self._detectors: dict[float | int, YoloOBBDetector] = {}

        # 프레임을 이동할 때마다 모델을 다시 로딩하지 않도록 미리 생성한다.
        for setting in settings:
            options = {
                "model_path": self._model_path,
                "confidence": setting if mode == "confidence" else fixed_confidence,
                "device": device,
            }
            if mode == "imgsz":
                options["imgsz"] = setting
            self._detectors[setting] = YoloOBBDetector(**options)

    def compare(self, frame: np.ndarray) -> np.ndarray:
        """원본 프레임을 보호하면서 네 가지 탐지 결과를 2x2 영상으로 반환한다."""
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame은 NumPy 배열이어야 합니다.")
        if frame.size == 0:
            raise ValueError("비어 있는 프레임입니다.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("BGR 3채널 영상이어야 합니다.")
        if frame.dtype != np.uint8:
            raise ValueError("프레임 자료형은 uint8이어야 합니다.")

        # 동일한 원본을 모든 설정에 사용하여 비교 조건을 통제한다.
        panels = [self._create_panel(frame, setting) for setting in self._settings]
        return self._combine_panels(panels)

    def _create_panel(self, frame: np.ndarray, setting: float | int) -> np.ndarray:
        """개별 설정의 OBB 탐지 결과와 정보 헤더를 생성한다."""
        detector = self._detectors[setting]
        detections = detector.detect(frame.copy())

        # 탐지는 원본 영상으로 수행하고 화면 표시용 영상만 축소한다.
        rendered = self._renderer.render(frame.copy(), detections)
        panel = self._resize_frame(rendered)

        # 탐지 건수는 중복 및 오탐지를 포함할 수 있으므로 Detections로 표시한다.
        if self._mode == "confidence":
            label = f"CONF: {setting:.2f} | Detections: {len(detections)}"
        else:
            label = (f"ImgSz: {setting} | CONF: {self._fixed_confidence:.2f}"
                     f" | Detections: {len(detections)}")

        header = np.zeros((36, panel.shape[1], 3), dtype=panel.dtype)
        cv2.putText(header, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.60, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack((header, panel))

    @staticmethod
    def _resize_frame(frame: np.ndarray) -> np.ndarray:
        """원본 종횡비를 유지하며 표시용 영상의 너비를 조정한다."""
        height, width = frame.shape[:2]
        scale = DISPLAY_WIDTH / width
        display_height = max(1, int(height * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        return cv2.resize(frame, (DISPLAY_WIDTH, display_height),
                          interpolation=interpolation)

    @staticmethod
    def _combine_panels(panels: list[np.ndarray]) -> np.ndarray:
        """동일한 크기의 화면 네 개를 가로와 세로 방향으로 결합한다."""
        if len(panels) != 4:
            raise ValueError("4개의 비교 화면이 필요합니다.")
        if any(panel.shape != panels[0].shape for panel in panels):
            raise ValueError("비교 화면의 크기가 서로 다릅니다.")
        top = np.hstack((panels[0], panels[1]))
        bottom = np.hstack((panels[2], panels[3]))
        return np.vstack((top, bottom))


class ConfidenceComparator(OBBComparator):
    """기존 ConfidenceComparator 사용 코드와의 호환성을 유지한다."""

    def __init__(self, model_path: str | Path,
                 confidences: tuple[float, ...] = CONFIDENCES,
                 device: str | None = DEVICE) -> None:
        """기존 생성자 인자를 범용 비교 클래스에 전달한다."""
        super().__init__(model_path, confidences, device, mode="confidence")


class ComparisonViewer:
    """비교 화면의 출력, 프레임 이동, 캐싱 및 이미지 저장을 담당한다."""

    def __init__(self, comparator: OBBComparator, frames: list[np.ndarray],
                 save_dir: str | Path = SAVE_DIR) -> None:
        """외부에서 비교 객체와 프레임을 전달받아 초기화한다."""
        if not frames:
            raise ValueError("비교할 프레임이 없습니다.")
        self._comparator = comparator
        self._frames = frames
        self._save_dir = Path(save_dir)
        self._index = 0
        self._cache: dict[int, np.ndarray] = {}

    def run(self) -> None:
        """키보드 입력에 따라 화면을 제어하고 종료 시 자원을 해제한다."""
        try:
            while True:
                display = self._add_footer(self._get_current_image())
                cv2.imshow(WINDOW_NAME, display)
                key = cv2.waitKey(0) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("a"), ord("A")):
                    self._move(-1)
                elif key in (ord("d"), ord("D")):
                    self._move(1)
                elif key in (ord("s"), ord("S")):
                    self._save_image(display)
        finally:
            cv2.destroyAllWindows()

    def _get_current_image(self) -> np.ndarray:
        """처음 방문한 프레임만 추론하고 이미 비교한 화면은 재사용한다."""
        if self._index not in self._cache:
            print(f"프레임 비교 중: {self._index + 1}/{len(self._frames)}")
            self._cache[self._index] = self._comparator.compare(self._frames[self._index])
        return self._cache[self._index]

    def _move(self, offset: int) -> None:
        """프레임 인덱스가 유효한 범위를 벗어나지 않도록 이동한다."""
        self._index = max(0, min(self._index + offset, len(self._frames) - 1))

    def _add_footer(self, image: np.ndarray) -> np.ndarray:
        """현재 프레임 번호와 키보드 사용법을 하단에 추가한다."""
        footer = np.zeros((40, image.shape[1], 3), dtype=image.dtype)
        label = (f"Frame: {self._index + 1}/{len(self._frames)}"
                 " | A/D: Move | S: Save | Q/ESC: Quit")
        cv2.putText(footer, label, (10, 27), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack((image, footer))

    def _save_image(self, image: np.ndarray) -> None:
        """현재 비교 화면을 PNG 파일로 저장한다."""
        self._save_dir.mkdir(parents=True, exist_ok=True)
        save_path = self._save_dir / f"comparison_frame_{self._index + 1:03d}.png"
        # 같은 실험에서 같은 프레임을 저장하면 기존 파일을 덮어쓴다.
        if cv2.imwrite(str(save_path), image):
            print(f"이미지 저장 완료: {save_path}")
        else:
            print(f"이미지 저장 실패: {save_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI 실행 옵션을 분석한다. argv를 전달하면 단위 테스트에도 사용할 수 있다."""
    parser = argparse.ArgumentParser(description="Smart Parking OBB Comparison")
    parser.add_argument("--mode", choices=("confidence", "imgsz"),
                        default="confidence", help="비교 실험 종류")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """동일한 프레임을 수집하고 선택한 모드로 비교 화면을 실행한다."""
    args = parse_args(argv)
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {VIDEO_PATH}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}")

    print(f"실험 모드: {args.mode}")
    frames = FrameSampler(VIDEO_PATH).collect(frame_count=FRAME_COUNT, interval=FRAME_INTERVAL)
    print(f"수집된 프레임: {len(frames)}개")

    comparator = OBBComparator(model_path=MODEL_PATH, device=DEVICE, mode=args.mode,
                               confidences=CONFIDENCES, image_sizes=IMAGE_SIZES,
                               fixed_confidence=FIXED_CONFIDENCE)
    # 실험 종류별 저장 폴더를 분리하여 서로 다른 결과가 덮어쓰이지 않도록 한다.
    viewer = ComparisonViewer(comparator, frames, save_dir=SAVE_DIR / args.mode)
    viewer.run()


# 다른 모듈에서 import할 때는 GUI와 모델 추론을 자동 실행하지 않는다.
if __name__ == "__main__":
    main()
