
from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from scripts.benchmark_obb import (
    BenchmarkResult,
    FrameSampler,
    OBBBenchmark,
    print_results
)

from vision.sources.camera import FrameKind, FrameRead


MODULE_PATH = "scripts.benchmark_obb"


# ==========================================
# 공통 테스트 데이터
# ==========================================

@pytest.fixture
def result() -> BenchmarkResult:
    """성능 측정 결과 검증에 사용할 데이터 객체를 생성한다."""

    return BenchmarkResult(
        confidence=0.25,
        frame_count=30,
        total_detections=1500,
        elapsed_seconds=3.0
    )


@pytest.fixture
def frame() -> np.ndarray:
    """실제 영상 대신 사용할 검은색 BGR 프레임을 생성한다."""

    return np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )


@pytest.fixture
def mock_camera():
    """실제 영상 입력을 대신할 Camera Mock 객체를 생성한다."""

    # Camera 생성자를 Mock으로 대체하여 실제 파일 접근을 방지한다.
    with patch(f"{MODULE_PATH}.Camera") as camera_class:

        camera = camera_class.return_value

        # 실제 Camera.open()의 인터페이스와 동일하게 설정한다.
        camera.open.return_value = None
        camera.is_opened.return_value = True

        yield camera


@pytest.fixture
def sampler() -> FrameSampler:
    """프레임 수집 테스트에 사용할 객체를 생성한다."""

    return FrameSampler("videos/test.mp4")


@pytest.fixture
def benchmark() -> OBBBenchmark:
    """성능 측정 테스트에 사용할 객체를 생성한다."""

    return OBBBenchmark(
        model_path="models/test-obb.pt",
        device="cpu"
    )


# ==========================================
# BenchmarkResult 계산 검증
# ==========================================

def test_average_detections(result):
    """프레임당 평균 탐지 건수가 정확한지 검증한다."""

    # 전체 탐지 건수 1500을 프레임 수 30으로 나눈다.
    assert result.average_detections == pytest.approx(50.0)


def test_average_latency(result):
    """평균 처리 시간이 밀리초 단위로 계산되는지 검증한다."""

    # 3초 / 30프레임 * 1000 = 100ms
    assert result.average_latency_ms == pytest.approx(100.0)


def test_fps(result):
    """초당 처리 프레임 수가 정확한지 검증한다."""

    # 30프레임 / 3초 = 10 FPS
    assert result.fps == pytest.approx(10.0)


def test_zero_frame_count():
    """프레임 수가 0일 때 나눗셈 오류가 없는지 검증한다."""

    result = BenchmarkResult(
        confidence=0.25,
        frame_count=0,
        total_detections=0,
        elapsed_seconds=0.0
    )

    assert result.average_detections == 0.0
    assert result.average_latency_ms == 0.0
    assert result.fps == 0.0


def test_zero_elapsed_time():
    """측정 시간이 0일 때 FPS 계산 오류를 방지하는지 검증한다."""

    result = BenchmarkResult(
        confidence=0.25,
        frame_count=30,
        total_detections=1500,
        elapsed_seconds=0.0
    )

    assert result.fps == 0.0


def test_result_immutable(result):
    """측정이 완료된 결과 객체를 변경할 수 없는지 검증한다."""

    # frozen=True가 적용된 데이터 객체는 수정할 수 없어야 한다.
    with pytest.raises(FrozenInstanceError):
        result.confidence = 0.16


# ==========================================
# FrameSampler 프레임 수집 검증
# ==========================================

def test_collect_frames(sampler, mock_camera, frame):
    """목표한 개수만큼 프레임을 수집하는지 검증한다."""

    # Camera가 정상적인 프레임을 반복 반환하도록 설정한다.
    mock_camera.read.return_value = FrameRead(
        kind=FrameKind.FRAME,
        frame=frame
    )

    frames = sampler.collect(
        frame_count=3,
        interval=1
    )

    # 목표한 프레임 수에 도달하면 수집을 종료해야 한다.
    assert len(frames) == 3
    assert mock_camera.read.call_count == 3

    # 정상 종료 시 영상 자원이 해제되어야 한다.
    mock_camera.close.assert_called_once()


def test_open_returns_none(sampler, mock_camera, frame):
    """open()이 None을 반환해도 정상 수집하는지 검증한다."""

    # BUG-004 재발 방지를 위한 회귀 테스트다.
    mock_camera.open.return_value = None
    mock_camera.is_opened.return_value = True

    mock_camera.read.return_value = FrameRead(
        kind=FrameKind.FRAME,
        frame=frame
    )

    frames = sampler.collect(
        frame_count=1,
        interval=1
    )

    # 반환값이 None이어도 실제 영상이 열렸다면 성공해야 한다.
    assert len(frames) == 1

    mock_camera.open.assert_called_once()
    mock_camera.is_opened.assert_called_once()
    mock_camera.close.assert_called_once()


def test_collect_interval(sampler, mock_camera, frame):
    """지정된 간격에 해당하는 프레임만 수집하는지 검증한다."""

    # 각 프레임에 인덱스 값을 채워 서로 구분할 수 있도록 한다.
    source_frames = [
        FrameRead(
            kind=FrameKind.FRAME,
            frame=np.full_like(frame, index)
        )
        for index in range(7)
    ]

    mock_camera.read.side_effect = source_frames

    frames = sampler.collect(
        frame_count=3,
        interval=3
    )

    # 0, 3, 6번 프레임만 수집되어야 한다.
    assert len(frames) == 3

    assert [
        int(item[0, 0, 0])
        for item in frames
    ] == [0, 3, 6]

    # 6번 인덱스까지 도달하려면 총 7회 읽어야 한다.
    assert mock_camera.read.call_count == 7


def test_frame_copy(sampler, mock_camera, frame):
    """수집된 프레임이 원본과 독립적인지 검증한다."""

    mock_camera.read.return_value = FrameRead(
        kind=FrameKind.FRAME,
        frame=frame
    )

    frames = sampler.collect(
        frame_count=1,
        interval=1
    )

    # 수집된 프레임은 원본과 다른 메모리를 사용해야 한다.
    assert not np.shares_memory(frames[0], frame)

    # 복사본의 픽셀을 변경하여 원본 보호 여부를 확인한다.
    frames[0][0, 0, 0] = 255

    assert frame[0, 0, 0] == 0


def test_collect_eof(sampler, mock_camera, frame):
    """목표 프레임 수보다 먼저 영상이 종료되는 상황을 검증한다."""

    mock_camera.read.side_effect = [
        FrameRead(
            kind=FrameKind.FRAME,
            frame=frame
        ),
        FrameRead(kind=FrameKind.EOF)
    ]

    frames = sampler.collect(
        frame_count=30,
        interval=1
    )

    # 영상이 먼저 종료되면 현재까지 수집한 프레임을 반환한다.
    assert len(frames) == 1

    mock_camera.close.assert_called_once()


def test_collect_empty_video(sampler, mock_camera):
    """수집 가능한 영상 프레임이 없는 경우를 검증한다."""

    mock_camera.read.return_value = FrameRead(
        kind=FrameKind.EOF
    )

    # 프레임이 하나도 없으면 성능 실험을 진행할 수 없다.
    with pytest.raises(RuntimeError):
        sampler.collect()

    mock_camera.close.assert_called_once()


def test_camera_open_failure(sampler, mock_camera):
    """실제 영상 연결에 실패한 경우를 검증한다."""

    mock_camera.is_opened.return_value = False

    with pytest.raises(RuntimeError):
        sampler.collect()

    # 연결 실패 시 프레임 읽기를 수행하지 않아야 한다.
    mock_camera.read.assert_not_called()

    # 예외가 발생해도 영상 자원이 해제되어야 한다.
    mock_camera.close.assert_called_once()


def test_camera_open_exception(sampler, mock_camera):
    """Camera.open()에서 예외가 발생하는 상황을 검증한다."""

    mock_camera.open.side_effect = RuntimeError(
        "Open failed"
    )

    with pytest.raises(RuntimeError, match="Open failed"):
        sampler.collect()

    mock_camera.read.assert_not_called()
    mock_camera.close.assert_called_once()


def test_camera_read_error(sampler, mock_camera):
    """영상 읽기 오류가 발생해도 자원이 해제되는지 검증한다."""

    mock_camera.read.return_value = FrameRead(
        kind=FrameKind.ERROR
    )

    with pytest.raises(RuntimeError):
        sampler.collect()

    mock_camera.close.assert_called_once()


@pytest.mark.parametrize("frame_count", [0, -1])
def test_invalid_frame_count(sampler, frame_count):
    """0 이하의 목표 프레임 수를 거부하는지 검증한다."""

    with pytest.raises(ValueError):
        sampler.collect(frame_count=frame_count)


@pytest.mark.parametrize("interval", [0, -1])
def test_invalid_interval(sampler, interval):
    """0 이하의 프레임 수집 간격을 거부하는지 검증한다."""

    with pytest.raises(ValueError):
        sampler.collect(interval=interval)


@pytest.mark.parametrize("value", [None, True, 1.5, "10"])
def test_invalid_frame_count_type(sampler, value):
    """정수가 아닌 프레임 수 설정값을 거부하는지 검증한다."""

    with pytest.raises(TypeError):
        sampler.collect(frame_count=value)


@pytest.mark.parametrize("value", [None, True, 1.5, "10"])
def test_invalid_interval_type(sampler, value):
    """정수가 아닌 수집 간격 설정값을 거부하는지 검증한다."""

    with pytest.raises(TypeError):
        sampler.collect(interval=value)


# ==========================================
# OBBBenchmark 성능 측정 검증
# ==========================================

def test_measure(benchmark, frame):
    """탐지 건수와 처리 시간이 정확하게 집계되는지 검증한다."""

    with patch(
        f"{MODULE_PATH}.YoloOBBDetector"
    ) as detector_class, patch(
        f"{MODULE_PATH}.perf_counter"
    ) as timer:

        detector = detector_class.return_value

        # 첫 번째 결과는 워밍업이며 이후 두 결과만 측정한다.
        detector.detect.side_effect = [
            [MagicMock()] * 100,
            [MagicMock()] * 3,
            [MagicMock()] * 4
        ]

        # 두 프레임의 처리 시간을 각각 0.1초, 0.2초로 설정한다.
        timer.side_effect = [
            1.0, 1.1,
            2.0, 2.2
        ]

        result = benchmark.run(
            frames=[frame, frame],
            confidences=(0.25,)
        )[0]

        # 워밍업을 포함하여 detect는 총 3회 호출된다.
        assert detector.detect.call_count == 3

        # 워밍업에서 탐지한 100건은 집계에서 제외해야 한다.
        assert result.total_detections == 7

        assert result.frame_count == 2
        assert result.confidence == 0.25

        # 실제 측정 대상 두 프레임의 처리 시간만 집계한다.
        assert result.elapsed_seconds == pytest.approx(0.3)
        assert result.average_detections == pytest.approx(3.5)
        assert result.average_latency_ms == pytest.approx(150.0)


def test_run_multiple_confidences(benchmark, frame):
    """설정값별로 독립적인 실험을 수행하는지 검증한다."""

    with patch(
        f"{MODULE_PATH}.YoloOBBDetector"
    ) as detector_class:

        detector = detector_class.return_value
        detector.detect.return_value = [MagicMock()]

        confidences = (0.25, 0.20, 0.16, 0.10)

        results = benchmark.run(
            frames=[frame, frame],
            confidences=confidences
        )

        # 설정값마다 하나의 실험 결과를 반환해야 한다.
        assert len(results) == 4

        assert [
            item.confidence
            for item in results
        ] == list(confidences)

        # 실제 생성자에 전달된 confidence도 확인한다.
        assert [
            call.kwargs["confidence"]
            for call in detector_class.call_args_list
        ] == list(confidences)

        # 실험마다 탐지기를 새롭게 생성하는지 확인한다.
        assert detector_class.call_count == 4

        # 설정별 워밍업 1회와 측정 2회를 수행해야 한다.
        assert detector.detect.call_count == 12


def test_benchmark_preserves_frames(benchmark, frame):
    """성능 측정 과정에서 원본 프레임이 보존되는지 검증한다."""

    with patch(
        f"{MODULE_PATH}.YoloOBBDetector"
    ) as detector_class:

        detector = detector_class.return_value

        # 입력 프레임을 변경하는 탐지기 동작을 가정한다.
        def mutate_frame(input_frame):
            input_frame[:] = 255
            return []

        detector.detect.side_effect = mutate_frame

        original = frame.copy()

        benchmark.run(
            frames=[frame],
            confidences=(0.25,)
        )

        # 탐지기가 입력을 수정해도 실험용 원본은 유지되어야 한다.
        np.testing.assert_array_equal(frame, original)


def test_benchmark_empty_frames(benchmark):
    """실험용 영상 프레임이 없을 때 실행을 중단하는지 검증한다."""

    with pytest.raises(ValueError):
        benchmark.run(
            frames=[],
            confidences=(0.25,)
        )


def test_benchmark_empty_confidences(benchmark, frame):
    """비교할 confidence가 없을 때 실행을 중단하는지 검증한다."""

    with pytest.raises(ValueError):
        benchmark.run(
            frames=[frame],
            confidences=()
        )


# ==========================================
# 실험 결과 출력 검증
# ==========================================

def test_print_results(result, capsys):
    """실험 결과와 주요 지표가 정상적으로 출력되는지 검증한다."""

    print_results([result])

    # 콘솔로 출력된 문자열을 가져온다.
    output = capsys.readouterr().out

    assert "OBB Benchmark Results" in output
    assert "0.25" in output
    assert "1500" in output
    assert "50.00" in output
    assert "100.00" in output


def test_print_empty_results(capsys):
    """실험 결과가 없을 때 안내 문구가 출력되는지 검증한다."""

    print_results([])

    output = capsys.readouterr().out

    assert "출력할 실험 결과가 없습니다." in output
