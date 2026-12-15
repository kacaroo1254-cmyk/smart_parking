
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from math import isfinite

import cv2
import numpy as np


class FrameKind(Enum):
    """영상 읽기 결과 상태."""

    FRAME = "FRAME"
    EOF = "EOF"
    ERROR = "ERROR"


@dataclass(frozen=True, eq=False)
class FrameRead:
    """영상 읽기 결과를 전달하는 데이터 객체."""

    kind: FrameKind
    frame: np.ndarray | None = None
    source_time_ms: float | None = None


class Camera:
    """영상 입력 및 자원 관리를 담당하는 클래스."""

    def __init__(self, source: str | Path | int):
        self._source = (
            str(source) if isinstance(source, Path) else source
        )

        self._capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        """영상 입력 장치를 연다."""

        self.close()

        try:
            self._capture = cv2.VideoCapture(self._source)

            if not self.is_opened():
                raise RuntimeError(
                    f"영상을 열 수 없습니다: {self._source}"
                )

        except (cv2.error, RuntimeError):
            self.close()
            raise

    def read(self) -> FrameRead:
        """프레임을 읽고 상태를 구분하여 반환한다."""

        if not self.is_opened():
            return FrameRead(FrameKind.ERROR)

        try:
            ret, frame = self._capture.read()

            if ret and frame is not None and frame.size > 0:

                source_time_ms = self._capture.get(
                    cv2.CAP_PROP_POS_MSEC
                )

                if (
                    isinstance(self._source, int)
                    or not isfinite(source_time_ms)
                    or source_time_ms < 0
                ):
                    source_time_ms = None

                return FrameRead(
                    kind=FrameKind.FRAME,
                    frame=frame,
                    source_time_ms=source_time_ms
                )

            if self._is_eof():
                return FrameRead(FrameKind.EOF)

            return FrameRead(FrameKind.ERROR)

        except cv2.error:
            return FrameRead(FrameKind.ERROR)

    def is_opened(self) -> bool:
        """영상 입력 연결 상태를 확인한다."""

        return (
            self._capture is not None
            and self._capture.isOpened()
        )

    def _is_eof(self) -> bool:
        """파일의 프레임 위치를 이용해 EOF를 추정한다."""

        if self._capture is None:
            return False

        if isinstance(self._source, int):
            return False

        total_frames = self._capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        current_frame = self._capture.get(
            cv2.CAP_PROP_POS_FRAMES
        )

        return (
            isfinite(total_frames)
            and isfinite(current_frame)
            and total_frames > 0
            and current_frame >= total_frames
        )

    def close(self) -> None:
        """영상 자원을 해제하고 내부 상태를 초기화한다."""

        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None
