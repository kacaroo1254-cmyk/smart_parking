
from pathlib import Path
from time import perf_counter

import cv2

from vision.sources.camera import Camera, FrameKind
from vision.detectors.yolo_obb_detector import YoloOBBDetector
from vision.renderers.detection_renderer import DetectionRenderer


# ==========================================
# 경로 설정
# ==========================================

# 프로젝트 최상위 경로를 기준으로 파일 경로를 관리한다.
ROOT_DIR = Path(__file__).resolve().parents[1]

VIDEO_PATH = ROOT_DIR / "videos" / "parking.mp4"
MODEL_PATH = ROOT_DIR / "models" / "yolo26n-obb.pt"


# ==========================================
# 탐지 설정
# ==========================================

# Benchmark 실험을 통해 선정한 기본 실행 후보값이다.
# 아직 최종 운영 설정은 아니며 추가 검증이 필요하다.
CONFIDENCE = 0.16
IMGSZ = 640
DEVICE = "cpu"

WINDOW_NAME = "Smart Parking - OBB Preview"


# ==========================================
# 프로그램 실행
# ==========================================

def main() -> None:
    """
    OBB 차량 탐지 미리보기를 실행한다.

    영상 입력, 차량 탐지, 탐지 결과 시각화 및
    영상 자원 해제까지 전체 실행 흐름을 관리한다.
    """

    # ==========================================
    # 실행 파일 검증
    # ==========================================

    # 영상 파일이 존재하지 않으면 실행을 중단한다.
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"영상 파일을 찾을 수 없습니다: {VIDEO_PATH}"
        )

    # 모델 파일이 존재하지 않으면 실행을 중단한다.
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}"
        )

    # ==========================================
    # 객체 초기화
    # ==========================================

    # 영상 입력을 담당하는 Camera 객체를 생성한다.
    camera = Camera(VIDEO_PATH)

    # 차량 탐지를 담당하는 OBB 탐지기를 생성한다.
    detector = YoloOBBDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        device=DEVICE,
        imgsz=IMGSZ
    )

    # 기존 시각화 모듈을 재사용한다.
    renderer = DetectionRenderer()

    try:

        # ==========================================
        # 영상 입력 시작
        # ==========================================

        # 영상 입력을 시작한다.
        camera.open()

        # open()의 반환값 대신 실제 연결 상태를 확인한다.
        if not camera.is_opened():
            raise RuntimeError(
                "영상을 열 수 없습니다."
            )

        # 크기를 조절할 수 있는 OpenCV 창을 생성한다.
        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        # 현재 적용된 탐지 설정을 콘솔에 출력한다.
        print("=" * 60)
        print("Smart Parking - OBB Preview")
        print("=" * 60)
        print(f"Confidence: {CONFIDENCE}")
        print(f"ImgSz: {IMGSZ}")
        print(f"Device: {DEVICE}")
        print("Q 또는 ESC: 종료")
        print("=" * 60)

        # ==========================================
        # 영상 처리 반복
        # ==========================================

        while True:

            # 영상 읽기부터 탐지까지의 처리 시간을 측정한다.
            start_time = perf_counter()

            # ==========================================
            # 영상 프레임 읽기
            # ==========================================

            frame_read = camera.read()

            # 영상이 종료되면 반복문을 종료한다.
            if frame_read.kind == FrameKind.EOF:
                print("영상 재생이 종료되었습니다.")
                break

            # 영상 읽기 오류를 정상 종료와 구분한다.
            if frame_read.kind == FrameKind.ERROR:
                raise RuntimeError(
                    "영상 프레임을 읽을 수 없습니다."
                )

            frame = frame_read.frame

            # 유효한 프레임이 존재하는지 확인한다.
            if frame is None:
                raise RuntimeError(
                    "영상 프레임이 존재하지 않습니다."
                )

            # ==========================================
            # OBB 차량 탐지
            # ==========================================

            # 현재 영상 프레임에서 차량을 탐지한다.
            detections = detector.detect(frame)

            # 영상 읽기와 탐지에 소요된 시간을 계산한다.
            elapsed_time = perf_counter() - start_time

            # 0으로 나누는 오류를 방지하면서 FPS를 계산한다.
            fps = (
                1.0 / elapsed_time
                if elapsed_time > 0
                else 0.0
            )

            # ==========================================
            # 탐지 결과 시각화
            # ==========================================

            # 공통 렌더러를 이용하여 OBB 경계 상자,
            # 탐지 정보 및 FPS를 영상에 표시한다.
            rendered = renderer.render(
                frame,
                detections,
                fps=fps
            )

            # 현재 적용된 신뢰도와 해상도를 표시한다.
            settings_text = (
                f"CONF: {CONFIDENCE:.2f}"
                f" | IMGSZ: {IMGSZ}"
            )

            cv2.putText(
                rendered,
                settings_text,
                (15, rendered.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            # ==========================================
            # 영상 출력 및 키보드 입력
            # ==========================================

            # 탐지 결과가 표시된 영상을 출력한다.
            cv2.imshow(
                WINDOW_NAME,
                rendered
            )

            # 키보드 입력을 확인한다.
            key = cv2.waitKey(1) & 0xFF

            # Q 또는 ESC 키를 누르면 실행을 종료한다.
            if key in (ord("q"), ord("Q"), 27):
                break

    finally:

        # ==========================================
        # 영상 자원 해제
        # ==========================================

        # 예외 발생 여부와 관계없이 영상 자원을 해제한다.
        camera.close()

        # OpenCV에서 생성한 모든 창을 종료한다.
        cv2.destroyAllWindows()

        print("영상 자원 해제 완료")


# ==========================================
# 프로그램 실행 진입점
# ==========================================

if __name__ == "__main__":
    main()
