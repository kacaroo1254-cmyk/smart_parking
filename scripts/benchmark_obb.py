import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from vision.sources.camera import Camera, FrameKind
from vision.detectors.yolo_obb_detector import YoloOBBDetector


# ==========================================
# 실험 환경 설정
# ==========================================

# 현재 파일의 위치를 기준으로 프로젝트 최상위 경로를 구한다.
# 실행 위치에 따라 상대 경로가 달라지는 문제를 방지한다.
BASE_DIR = Path(__file__).resolve().parents[1]

# 실험에 사용할 영상 및 OBB 모델 파일 경로를 지정한다.
VIDEO_PATH = BASE_DIR / "videos" / "parking.mp4"
MODEL_PATH = BASE_DIR / "models" / "yolo26n-obb.pt"

# 모든 실험에서 동일한 CPU 실행 환경을 사용한다.
DEVICE = "cpu"

# 설정값별로 비교할 영상 프레임 수를 지정한다.
FRAME_COUNT = 30

# 연속된 영상 중 10프레임 간격으로 실험 데이터를 수집한다.
FRAME_INTERVAL = 10

# 기존 설정값을 기준으로 신뢰도 임계값을 단계적으로 낮춘다.
CONFIDENCES = (
    0.25,
    0.20,
    0.16,
    0.10
)

# 해상도 비교 실험에 사용할 고정 신뢰도
FIXED_CONFIDENCE = 0.16

# 비교 실험에 사용할 추론 해상도 목록
IMAGE_SIZES = (
    None,
    640,
    960,
    1024,
    1280,
    1600
)

# ==========================================
# 실험 결과 데이터 객체
# ==========================================

@dataclass(frozen=True)
class BenchmarkResult:
    """
    OBB 차량 탐지 성능 실험 결과를 저장하는 불변 데이터 객체.

    신뢰도와 추론 해상도에 따른 탐지 건수 및
    처리 시간을 비교하는 데 사용한다.
    """

    # 실험에 사용한 탐지 신뢰도 임계값
    confidence: float

    # 실험에 사용한 영상 프레임 수
    frame_count: int

    # 전체 프레임에서 탐지된 차량의 누적 건수
    total_detections: int

    # 전체 탐지 처리 시간(초)
    elapsed_seconds: float

    # 실험에 사용한 추론 해상도
    # None은 모델의 기존 해상도 설정을 의미한다.
    imgsz: int | None = None

    @property
    def average_detections(self) -> float:
        """프레임당 평균 차량 탐지 수를 반환한다."""

        # 프레임이 없는 경우 0으로 나누는 오류를 방지한다.
        if self.frame_count == 0:
            return 0.0

        return self.total_detections / self.frame_count

    @property
    def average_latency_ms(self) -> float:
        """프레임당 평균 탐지 처리 시간(ms)을 반환한다."""

        # 유효한 프레임이 없는 경우 처리 시간을 0으로 반환한다.
        if self.frame_count == 0:
            return 0.0

        # 초 단위의 평균 처리 시간을 밀리초 단위로 변환한다.
        return (
            self.elapsed_seconds / self.frame_count
        ) * 1000

    @property
    def fps(self) -> float:
        """탐지 처리 기준 초당 프레임 수를 반환한다."""

        # 측정 시간이 0 이하인 경우 나눗셈 오류를 방지한다.
        if self.elapsed_seconds <= 0:
            return 0.0

        return self.frame_count / self.elapsed_seconds


# ==========================================
# 실험용 영상 프레임 수집 클래스
# ==========================================

class FrameSampler:
    """
    성능 비교 실험에 사용할 영상 프레임을 수집한다.

    동일한 프레임을 여러 탐지 설정에 재사용하여
    일관된 조건에서 성능을 비교할 수 있도록 한다.
    """

    def __init__(self, video_path: str | Path) -> None:
        """
        프레임 수집에 사용할 영상 경로를 설정한다.

        Args:
            video_path: 실험에 사용할 영상 파일 경로.
        """

        # 문자열 또는 Path로 전달된 경로를 Path 객체로 통일한다.
        self._video_path = Path(video_path)

    def collect(
        self,
        frame_count: int = 30,
        interval: int = 10
    ) -> list[np.ndarray]:
        """
        지정된 간격으로 영상 프레임을 수집한다.

        Args:
            frame_count: 최대 수집 프레임 수.
            interval: 프레임 수집 간격.

        Returns:
            성능 비교에 사용할 영상 프레임 목록.

        Raises:
            TypeError: 설정값의 자료형이 잘못된 경우.
            ValueError: 설정값이 유효하지 않은 경우.
            RuntimeError: 영상 읽기 또는 수집에 실패한 경우.
        """

        # ==========================================
        # 입력값 유효성 검증
        # ==========================================

        # 프레임 수와 수집 간격은 정수만 허용한다.
        # bool도 정수로 처리되는 것을 방지하기 위해 type을 사용한다.
        if type(frame_count) is not int:
            raise TypeError("frame_count는 정수여야 합니다.")

        if type(interval) is not int:
            raise TypeError("interval은 정수여야 합니다.")

        # 수집할 프레임이 반드시 하나 이상 존재하도록 제한한다.
        if frame_count <= 0:
            raise ValueError("frame_count는 0보다 커야 합니다.")

        # 잘못된 수집 간격과 나머지 연산 오류를 방지한다.
        if interval <= 0:
            raise ValueError("interval은 0보다 커야 합니다.")

        # ==========================================
        # 영상 입력 객체 및 수집 공간 생성
        # ==========================================

        # 기존 Camera 클래스를 재사용하여 영상 입력을 처리한다.
        camera = Camera(self._video_path)

        # 수집된 영상 프레임을 저장할 리스트를 생성한다.
        frames: list[np.ndarray] = []

        # 현재까지 읽은 영상 프레임의 인덱스를 관리한다.
        frame_index = 0

        try:

            # ==========================================
            # 영상 입력 시작 및 연결 상태 확인
            # ==========================================

            # Camera 객체를 통해 영상 입력을 시작한다.
            # open()은 성공 여부를 반환하지 않으므로
            # 반환값을 조건문에서 직접 검사하지 않는다.
            camera.open()

            # 실제 영상 연결 상태를 확인한다.
            # is_opened()의 반환값으로 영상 연결 여부를 판단한다.
            if not camera.is_opened():
                raise RuntimeError("영상을 열 수 없습니다.")

            # 목표 프레임 수에 도달할 때까지 영상을 읽는다.
            while len(frames) < frame_count:

                # Camera에서 다음 프레임의 읽기 결과를 가져온다.
                result = camera.read()

                # 영상이 종료되면 프레임 수집을 종료한다.
                if result.kind == FrameKind.EOF:
                    break

                # 영상 읽기 오류를 정상 종료와 구분하여 처리한다.
                if result.kind == FrameKind.ERROR:
                    raise RuntimeError("영상 프레임 읽기에 실패했습니다.")

                # 정상적인 영상 프레임이 존재하는지 확인한다.
                if result.frame is None:
                    raise RuntimeError("유효한 프레임이 없습니다.")

                # 지정된 간격에 해당하는 프레임만 수집한다.
                if frame_index % interval == 0:

                    # 원본 프레임과 독립된 데이터를 저장한다.
                    frames.append(result.frame.copy())

                # 다음 영상 프레임의 인덱스로 이동한다.
                frame_index += 1

        finally:

            # 정상 종료 또는 예외 발생 여부와 관계없이
            # 영상 입력 자원을 반드시 해제한다.
            camera.close()

        # ==========================================
        # 수집 결과 검증
        # ==========================================

        # 실험 가능한 프레임이 하나도 없으면 실행을 중단한다.
        if not frames:
            raise RuntimeError("수집된 영상 프레임이 없습니다.")

        # 성능 비교에 사용할 영상 프레임 목록을 반환한다.
        return frames


# ==========================================
# OBB 차량 탐지 성능 측정 클래스
# ==========================================

class OBBBenchmark:
    """
    동일한 영상 프레임을 사용하여
    confidence 및 imgsz 설정값별 차량 탐지 성능을 비교한다.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str | None = "cpu"
    ) -> None:
        """
        성능 측정에 사용할 모델과 실행 환경을 설정한다.

        Args:
            model_path: OBB 모델 파일 경로.
            device: 모델 추론에 사용할 실행 장치.
        """

        # 모델 경로를 Path 객체로 통일하여 관리한다.
        self._model_path = Path(model_path)

        # 모든 실험에서 동일한 실행 장치를 사용한다.
        self._device = device

    def run(
        self,
        frames: list[np.ndarray],
        confidences: tuple[float, ...] = (
            0.25,
            0.20,
            0.16,
            0.10
        )
    ) -> list[BenchmarkResult]:
        """
        여러 confidence 설정값에 대한 성능 실험을 수행한다.

        Args:
            frames: 실험에 사용할 영상 프레임 목록.
            confidences: 비교할 신뢰도 임계값 목록.

        Returns:
            각 설정값에 대한 성능 측정 결과 목록.
        """

        # 실험 대상 프레임이 존재하는지 확인한다.
        if not frames:
            raise ValueError("실험용 프레임이 없습니다.")

        # 비교할 confidence 설정값이 존재하는지 확인한다.
        if not confidences:
            raise ValueError("실험할 confidence가 없습니다.")

        # 설정값별 성능 측정 결과를 저장한다.
        results: list[BenchmarkResult] = []

        # 지정된 confidence마다 동일한 프레임으로 실험한다.
        for confidence in confidences:

            print(
                f"\n[Benchmark] confidence={confidence:.2f}"
            )

            # 개별 설정값에 대한 성능을 측정한다.
            result = self._measure(
                frames,
                confidence
            )

            # 측정이 완료된 실험 결과를 저장한다.
            results.append(result)

        return results

    def _measure(
            self,
            frames: list[np.ndarray],
            confidence: float,
            imgsz: int | None = None
    ) -> BenchmarkResult:
        """
        하나의 confidence 설정값에 대한 성능을 측정한다.

        Args:
            frames: 실험에 사용할 동일한 영상 프레임 목록.
            confidence: 이번 실험의 탐지 신뢰도 임계값.
            imgsz: 추론 해상도. None이면 기존 모델 설정을 사용한다.

        Returns:
            개별 성능 측정 결과.
        """

        # ==========================================
        # 탐지기 초기화
        # ==========================================

        # 실험 설정에 사용할 탐지기 생성 옵션을 구성한다.
        detector_options = {
            "model_path": self._model_path,
            "confidence": confidence,
            "device": self._device
        }

        # 추론 해상도가 지정된 경우에만 설정값을 추가한다.
        # 기존 Confidence 비교 실험의 호출 방식을 유지한다.
        if imgsz is not None:
            detector_options["imgsz"] = imgsz

        # 구성한 설정값으로 OBB 탐지기를 생성한다.
        detector = YoloOBBDetector(
            **detector_options
        )

        # ==========================================
        # 모델 워밍업
        # ==========================================

        # 최초 추론 시 발생하는 내부 초기화 비용을
        # 성능 측정 결과에서 줄이기 위해 사전 추론한다.
        detector.detect(frames[0].copy())

        # ==========================================
        # 측정 변수 초기화
        # ==========================================

        # 전체 프레임의 누적 차량 탐지 건수
        total_detections = 0

        # 전체 탐지 처리 시간(초)
        elapsed_seconds = 0.0

        # ==========================================
        # 프레임별 성능 측정
        # ==========================================

        for index, frame in enumerate(frames, start=1):

            # 실험용 원본 프레임이 변경되지 않도록 복사한다.
            input_frame = frame.copy()

            # 탐지 시작 시각을 기록한다.
            start_time = perf_counter()

            # 현재 프레임에서 차량을 탐지한다.
            detections = detector.detect(input_frame)

            # 탐지 종료 시각을 기록한다.
            end_time = perf_counter()

            # 이번 프레임의 탐지 처리 시간을 누적한다.
            elapsed_seconds += end_time - start_time

            # 현재 프레임에서 탐지된 차량 수를 누적한다.
            total_detections += len(detections)

            # 실험 진행 상황을 출력한다.
            # 출력 시간은 탐지 처리 시간에 포함하지 않는다.
            print(
                f"[{index:02d}/{len(frames):02d}] "
                f"Vehicles: {len(detections)}"
            )

        # ==========================================
        # 성능 측정 결과 반환
        # ==========================================

        # 실험에 사용한 해상도까지 결과 객체에 저장한다.
        return BenchmarkResult(
            confidence=confidence,
            frame_count=len(frames),
            total_detections=total_detections,
            elapsed_seconds=elapsed_seconds,
            imgsz=imgsz
        )

    def run_imgsz(
        self,
        frames: list[np.ndarray],
        confidence: float = 0.16,
        image_sizes: tuple[int | None, ...] = (
            None,
            640,
            960,
            1024,
            1280,
            1600
        )
    ) -> list[BenchmarkResult]:
        """
        동일한 영상 프레임과 confidence를 유지하면서
        추론 해상도별 성능 비교 실험을 수행한다.

        Args:
            frames: 실험에 사용할 영상 프레임 목록.
            confidence: 모든 실험에 공통으로 적용할 신뢰도.
            image_sizes: 비교할 추론 해상도 목록.

        Returns:
            추론 해상도별 성능 측정 결과 목록.
        """

        # 실험 대상 프레임이 존재하는지 검증한다.
        if not frames:
            raise ValueError("실험용 프레임이 없습니다.")

        # 비교할 추론 해상도가 존재하는지 검증한다.
        if not image_sizes:
            raise ValueError("비교할 추론 해상도가 없습니다.")

        # 해상도별 성능 측정 결과를 저장한다.
        results: list[BenchmarkResult] = []

        # 지정된 해상도마다 동일한 프레임으로 실험한다.
        for imgsz in image_sizes:

            # None인 경우 기존 모델 설정임을 표시한다.
            size_label = (
                "Default"
                if imgsz is None
                else str(imgsz)
            )

            # 현재 실험 설정값을 콘솔에 출력한다.
            print(
                f"\n[Benchmark] "
                f"confidence={confidence:.2f}, "
                f"imgsz={size_label}"
            )

            # 기존 공통 성능 측정 메서드를 재사용한다.
            result = self._measure(
                frames=frames,
                confidence=confidence,
                imgsz=imgsz
            )

            # 해상도별 실험 결과를 저장한다.
            results.append(result)

        # 모든 해상도의 실험 결과를 반환한다.
        return results



# ==========================================
# 성능 측정 결과 출력
# ==========================================


def print_results(
    results: list[BenchmarkResult],
    mode: str = "confidence"
) -> None:
    """
    성능 측정 결과를 표 형태로 출력한다.

    Args:
        results: 성능 측정 결과 목록.
        mode: 실험 비교 방식(confidence 또는 imgsz).
    """

    # 출력할 실험 결과가 없는 경우 함수를 종료한다.
    if not results:
        print("출력할 실험 결과가 없습니다.")
        return

    # 실험 종류를 구분할 수 있도록 제목을 출력한다.
    print("\n" + "=" * 100)
    print(f"OBB Benchmark Results - {mode.upper()}")
    print("=" * 100)

    # 각 성능 지표의 출력 위치를 정렬한다.
    print(
        f"{'Confidence':>12}"
        f"{'ImgSz':>12}"
        f"{'Frames':>10}"
        f"{'Total':>10}"
        f"{'Avg Count':>12}"
        f"{'Time(s)':>12}"
        f"{'Latency(ms)':>16}"
        f"{'FPS':>10}"
    )

    print("-" * 100)

    # 실험 결과를 한 줄씩 출력한다.
    for result in results:

        # 해상도를 지정하지 않았다면 Default로 표시한다.
        size_label = (
            "Default"
            if result.imgsz is None
            else str(result.imgsz)
        )

        print(
            f"{result.confidence:>12.2f}"
            f"{size_label:>12}"
            f"{result.frame_count:>10d}"
            f"{result.total_detections:>10d}"
            f"{result.average_detections:>12.2f}"
            f"{result.elapsed_seconds:>12.2f}"
            f"{result.average_latency_ms:>16.2f}"
            f"{result.fps:>10.2f}"
        )

    print("=" * 100)

    # 첫 번째 실험 결과를 비교 기준으로 사용한다.
    baseline = results[0]

    print("\n[기준 설정 대비 변화]")

    for result in results[1:]:

        # 실험 모드에 따라 비교할 설정값을 구분한다.
        if mode == "imgsz":
            label = f"ImgSz {result.imgsz or 'Default'}"
        else:
            label = f"Confidence {result.confidence:.2f}"

        # 기준 설정 대비 평균 탐지 건수의 변화를 계산한다.
        count_diff = (
            result.average_detections
            - baseline.average_detections
        )

        # 기준 설정 대비 평균 처리 시간의 변화를 계산한다.
        latency_diff = (
            result.average_latency_ms
            - baseline.average_latency_ms
        )

        # 기준 설정 대비 FPS의 변화를 계산한다.
        fps_diff = result.fps - baseline.fps

        # 각 지표의 증가 및 감소를 부호와 함께 표시한다.
        print(
            f"{label}: "
            f"탐지 수 {count_diff:+.2f}건 | "
            f"처리 시간 {latency_diff:+.2f}ms | "
            f"FPS {fps_diff:+.2f}"
        )



# ==========================================
# CLI 실행 옵션 분석
# ==========================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    터미널에서 전달된 명령어 옵션을 분석한다.

    Args:
        argv: 분석할 옵션 목록. None이면 실제 터미널 인자를 사용한다.

    Returns:
        사용자가 선택한 실행 설정 정보.
    """

    # 명령어 옵션을 관리하는 분석 객체를 생성한다.
    parser = argparse.ArgumentParser(
        description="Smart Parking OBB Benchmark"
    )

    # Confidence 또는 imgsz 실험을 선택할 수 있도록 한다.
    parser.add_argument(
        "--mode",
        choices=("confidence", "imgsz"),
        default="confidence",
        help="성능 비교 실험 종류"
    )

    # 분석된 실행 옵션을 반환한다.
    return parser.parse_args(argv)


# ==========================================
# 성능 비교 실험 실행
# ==========================================

def main(argv: list[str] | None = None) -> None:
    """
    영상 프레임 수집부터 OBB 성능 측정 및
    실험 결과 출력까지 전체 과정을 실행한다.
    """

    # 터미널에서 전달한 실험 모드를 먼저 분석한다.
    args = parse_args(argv)

    # ==========================================
    # 실험 환경 정보 출력
    # ==========================================

    print("=" * 60)
    print("Smart Parking - OBB Benchmark")
    print("=" * 60)

    # 실험에 사용한 설정값을 출력하여 실행 조건을 확인한다.
    print(f"영상 경로: {VIDEO_PATH}")
    print(f"모델 경로: {MODEL_PATH}")
    print(f"실행 장치: {DEVICE}")
    print(f"목표 프레임 수: {FRAME_COUNT}")
    print(f"프레임 수집 간격: {FRAME_INTERVAL}")
    print(f"실험 모드: {args.mode}")
    if args.mode == "imgsz":
        print(f"고정 Confidence: {FIXED_CONFIDENCE}")
        print(f"비교 ImgSz: {IMAGE_SIZES}")
    else:
        print(f"비교 Confidence: {CONFIDENCES}")

    # ==========================================
    # 실험 파일 존재 여부 검증
    # ==========================================

    # 영상 파일이 존재하지 않으면 실험을 중단한다.
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"영상 파일을 찾을 수 없습니다: {VIDEO_PATH}"
        )

    # 모델 파일이 존재하지 않으면 실험을 중단한다.
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}"
        )

    # ==========================================
    # 실험용 영상 프레임 수집
    # ==========================================

    print("\n[1단계] 영상 프레임 수집")

    # 실험에 사용할 영상 프레임 수집 객체를 생성한다.
    sampler = FrameSampler(VIDEO_PATH)

    # 모든 비교 실험에서 사용할 동일한 프레임을 수집한다.
    frames = sampler.collect(
        frame_count=FRAME_COUNT,
        interval=FRAME_INTERVAL
    )

    # 실제 수집된 프레임 수와 영상 정보를 확인한다.
    print(f"수집 완료: {len(frames)}개")
    print(f"프레임 크기: {frames[0].shape}")
    print(f"프레임 자료형: {frames[0].dtype}")

    # ==========================================
    # 선택한 모드별 성능 측정
    # ==========================================

    print("\n[2단계] OBB 차량 탐지 성능 측정")

    # 성능 측정을 담당하는 객체를 생성한다.
    benchmark = OBBBenchmark(
        model_path=MODEL_PATH,
        device=DEVICE
    )

    # 선택한 모드에 따라 동일 프레임으로 실험한다.
    if args.mode == "imgsz":
        results = benchmark.run_imgsz(
            frames=frames,
            confidence=FIXED_CONFIDENCE,
            image_sizes=IMAGE_SIZES
        )
    else:
        results = benchmark.run(
            frames=frames,
            confidences=CONFIDENCES
        )

    # ==========================================
    # 성능 측정 결과 출력
    # ==========================================

    print("\n[3단계] 성능 측정 결과 비교")

    # 각 실험에서 측정한 데이터를 표 형태로 출력한다.
    print_results(results, mode=args.mode)

    print("\n모든 성능 비교 실험이 완료되었습니다.")

# ==========================================
# 프로그램 진입점
# ==========================================

# 이 파일을 직접 실행하거나 모듈로 실행할 때만 main()을 호출한다.
# 다른 모듈이나 테스트 코드에서 import할 때는 실험을 실행하지 않는다.
if __name__ == "__main__":
    main()
