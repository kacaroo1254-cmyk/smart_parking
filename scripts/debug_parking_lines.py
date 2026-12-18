from pathlib import Path

import cv2
import numpy as np


# ==========================================
# 경로 및 설정
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

IMAGE_PATH = (
    ROOT_DIR
    / "data/datasets/dlp/frames/DJI_0012_000000.jpg"
)

PREVIEW_SIZE = (640, 360)


# ==========================================
# 미리보기 이미지 변환
# ==========================================

def make_preview(frame):

    resized = cv2.resize(
        frame,
        PREVIEW_SIZE
    )

    # 흑백 이미지를 BGR 컬러 이미지로 변환
    if resized.ndim == 2:

        resized = cv2.cvtColor(
            resized,
            cv2.COLOR_GRAY2BGR
        )

    return resized


# ==========================================
# 프로그램 실행
# ==========================================

def main():

    # ==========================================
    # 1. 이미지 로딩
    # ==========================================

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise RuntimeError("이미지를 불러올 수 없습니다.")

    # ==========================================
    # 2. HSV 색상 공간 변환
    # ==========================================

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # ==========================================
    # 3. 흰색 범위 설정
    # ==========================================

    lower_white = np.array([0, 0, 170])
    upper_white = np.array([179, 60, 255])

    # ==========================================
    # 4. 흰색 마스크 생성
    # ==========================================

    white_mask = cv2.inRange(
        hsv,
        lower_white,
        upper_white
    )

    # ==========================================
    # 5. Morphology 커널 생성
    # ==========================================

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3)
    )

    # ==========================================
    # 6. Opening - 작은 노이즈 제거
    # ==========================================

    opened = cv2.morphologyEx(
        white_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # ==========================================
    # 7. Closing - 끊어진 영역 연결
    # ==========================================

    closed = cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        kernel
    )

    # ==========================================
    # 8. GaussianBlur - 노이즈 완화
    # ==========================================

    blurred = cv2.GaussianBlur(
        closed,
        (5, 5),
        0
    )

    # ==========================================
    # 9. Canny 경계 검출
    # ==========================================

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    # ==========================================
    # 10. HoughLinesP 직선 검출
    # ==========================================

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=50,
        maxLineGap=15
    )

    # ==========================================
    # 11. 직선 검출 결과 시각화
    # ==========================================

    rendered = image.copy()

    line_count = 0

    if lines is not None:

        print("Lines Shape:", lines.shape)

        for line in lines.reshape(-1, 4):

            x1, y1, x2, y2 = map(int, line)

            cv2.line(
                rendered,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                4
            )

            line_count += 1

    # ==========================================
    # 12. 검출 결과 출력
    # ==========================================

    print("=" * 50)
    print("Parking Line Detection")
    print("=" * 50)

    print("Image Shape:", image.shape)
    print("Detected Lines:", line_count)

    # ==========================================
    # 13. 비교 화면 구성
    # ==========================================

    top = np.hstack([
        make_preview(image),
        make_preview(white_mask),
        make_preview(opened)
    ])

    bottom = np.hstack([
        make_preview(closed),
        make_preview(edges),
        make_preview(rendered)
    ])

    comparison = np.vstack([
        top,
        bottom
    ])

    # ==========================================
    # 14. 화면 출력
    # ==========================================

    cv2.namedWindow(
        "Parking Line Detection",
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        "Parking Line Detection",
        1280,
        480
    )

    try:

        cv2.imshow(
            "Parking Line Detection",
            comparison
        )

        cv2.waitKey(0)

    finally:

        cv2.destroyAllWindows()


# ==========================================
# 프로그램 실행 진입점
# ==========================================

if __name__ == "__main__":
    main()