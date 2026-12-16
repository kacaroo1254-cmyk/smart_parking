from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from vision.sources.camera import Camera, FrameKind
from vision.detectors.detection import Detection
from vision.detectors.yolo_obb_detector import YoloOBBDetector


# ==========================================
# 경로 설정
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

VIDEO_PATH = ROOT_DIR / "videos" / "parking.mp4"

MODEL_PATH = ROOT_DIR / "models" / "yolo26n-obb.pt"


# ==========================================
# 탐지 설정
# ==========================================

CONFIDENCE = 0.25
DEVICE = "cpu"

WINDOW_NAME = "Smart Parking - OBB Preview"


# ==========================================
# 시각화 설정
# ==========================================

POLYGON_COLOR = (0, 255, 0)
BBOX_COLOR = (0, 255, 255)
TEXT_COLOR = (255, 255, 255)

LINE_THICKNESS = 2
FONT_SCALE = 0.5


# ==========================================
# 탐지 결과 시각화
# ==========================================

def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    show_bbox: bool = False
) -> None:
    """영상에 차량 탐지 결과를 그린다."""

    for detection in detections:

        # BBox 좌표 추출
        x1, y1, x2, y2 = map(
            int,
            detection.bbox
        )

        # 수평 경계 상자 그리기
        if show_bbox:
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                BBOX_COLOR,
                LINE_THICKNESS
            )

        # 회전 경계 상자 그리기
        if detection.polygon is not None:

            points = np.array(
                detection.polygon,
                dtype=np.int32
            ).reshape((-1, 1, 2))

            cv2.polylines(
                frame,
                [points],
                isClosed=True,
                color=POLYGON_COLOR,
                thickness=LINE_THICKNESS
            )

        # 차량 종류 및 신뢰도
        label = (
            f"{detection.class_name} "
            f"{detection.confidence:.2f}"
        )

        # 라벨 출력 위치
        text_x = max(0, x1)
        text_y = max(20, y1 - 10)

        # 라벨 그리기
        cv2.putText(
            frame,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            TEXT_COLOR,
            LINE_THICKNESS,
            cv2.LINE_AA
        )


# ==========================================
# 영상 상태 정보 시각화
# ==========================================

def draw_status(
    frame: np.ndarray,
    fps: float,
    vehicle_count: int
) -> None:
    """영상에 FPS와 탐지 차량 수를 표시한다."""

    # 상태 정보 문자열 생성
    fps_text = f"FPS: {fps:.1f}"

    count_text = f"Vehicles: {vehicle_count}"

    # 상태 정보 배경 그리기
    cv2.rectangle(
        frame,
        (10, 10),
        (230, 80),
        (0, 0, 0),
        -1
    )

    # FPS 표시
    cv2.putText(
        frame,
        fps_text,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        TEXT_COLOR,
        LINE_THICKNESS,
        cv2.LINE_AA
    )

    # 탐지 차량 수 표시
    cv2.putText(
        frame,
        count_text,
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        TEXT_COLOR,
        LINE_THICKNESS,
        cv2.LINE_AA
    )


# ==========================================
# 프로그램 실행
# ==========================================

def main() -> None:
    """OBB 차량 탐지 미리보기를 실행한다."""

    # 카메라 객체 생성
    camera = Camera(str(VIDEO_PATH))

    # 탐지기 객체 생성
    detector = YoloOBBDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        device=DEVICE
    )

    # BBox 표시 여부
    show_bbox = False

    try:

        # 영상 입력 시작
        camera.open()

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        print("OBB 미리보기 시작")
        print("Q: 종료")
        print("B: BBox 표시 전환")

        while True:

            start_time = perf_counter()

            # ==========================================
            # 영상 프레임 읽기
            # ==========================================

            frame_read = camera.read()

            if frame_read.kind == FrameKind.EOF:
                print("영상 재생이 종료되었습니다.")
                break

            if frame_read.kind == FrameKind.ERROR:
                raise RuntimeError(
                    "영상 프레임을 읽을 수 없습니다."
                )

            frame = frame_read.frame

            if frame is None:
                raise RuntimeError(
                    "영상 프레임이 존재하지 않습니다."
                )

            # ==========================================
            # 차량 탐지
            # ==========================================

            detections = detector.detect(frame)

            # ==========================================
            # 탐지 결과 시각화
            # ==========================================

            draw_detections(
                frame,
                detections,
                show_bbox=show_bbox
            )

            # ==========================================
            # FPS 계산
            # ==========================================

            elapsed_time = perf_counter() - start_time

            fps = (
                1.0 / elapsed_time
                if elapsed_time > 0
                else 0.0
            )

            # 상태 정보 표시
            draw_status(
                frame,
                fps,
                len(detections)
            )

            # ==========================================
            # 영상 출력 및 키보드 입력
            # ==========================================

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("b"):
                show_bbox = not show_bbox

    finally:

        camera.close()

        cv2.destroyAllWindows()

        print("영상 자원 해제 완료")


# ==========================================
# 프로그램 실행 진입점
# ==========================================

if __name__ == "__main__":
    main()
