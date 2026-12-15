from pathlib import Path
from time import perf_counter

import cv2

from vision.sources.camera import Camera, FrameKind
from vision.detectors.yolo_detector import YoloDetector


# ==========================================
# 실행 환경 설정
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = PROJECT_ROOT / "videos" / "parking.mp4"
MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n.pt"

CONFIDENCE = 0.25

VEHICLE_CLASSES = (
    "car",
    "motorcycle",
    "bus",
    "truck"
)


# ==========================================
# 탐지 결과 시각화
# ==========================================

def draw_detections(frame, detections):

    for detection in detections:

        x1, y1, x2, y2 = map(int, detection.bbox)

        label = (
            f"{detection.class_name} "
            f"{detection.confidence:.2f}"
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return frame


# ==========================================
# 실행 함수
# ==========================================

def main():

    camera = Camera(VIDEO_PATH)

    detector = YoloDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        vehicle_classes=VEHICLE_CLASSES,
        device="cpu"
    )

    try:

        camera.open()

        while True:

            start_time = perf_counter()

            result = camera.read()

            if result.kind is FrameKind.EOF:
                print("영상 재생 완료")
                break

            if result.kind is FrameKind.ERROR:
                raise RuntimeError("영상 읽기 실패")

            if result.frame is None:
                raise RuntimeError("프레임이 없습니다.")

            frame = result.frame

            detections = detector.detect(frame)

            draw_detections(frame, detections)

            elapsed_time = perf_counter() - start_time

            fps = (
                1 / elapsed_time
                if elapsed_time > 0 else 0
            )

            cv2.putText(
                frame,
                f"Vehicles: {len(detections)}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("Detector Preview", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()