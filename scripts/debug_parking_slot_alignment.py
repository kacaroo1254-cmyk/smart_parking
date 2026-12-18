import json
from pathlib import Path

import cv2
import numpy as np


# ==========================================
# 경로 및 설정
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

FRAME_DIR = (
    ROOT_DIR
    / "data/datasets/dlp/frames"
)

ANNOTATION_PATH = (
    ROOT_DIR
    / "data/datasets/dlp/annotations"
    / "DJI_0012_000000_slots_proposals.json"
)

WINDOW_NAME = "Parking Slot Alignment"

VIEW_WIDTH = 1280
VIEW_HEIGHT = 720

SLOT_COLOR = (255, 255, 0)


def main():

    # 1. 주차면 JSON 로딩
    with ANNOTATION_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    parking_slots = data["parking_slots"]

    reference_width = data["width"]
    reference_height = data["height"]

    # 2. 영상 프레임 목록 가져오기
    frame_paths = sorted(
        FRAME_DIR.glob("DJI_0012_*.jpg")
    )

    if not frame_paths:
        raise RuntimeError("추출된 이미지가 없습니다.")

    # 3. 현재 프레임 인덱스 초기화
    index = 0

    print(f"전체 프레임: {len(frame_paths)}")
    print(f"등록된 주차면: {len(parking_slots)}")

    # 4. 프레임 탐색 반복 처리
    while True:

        frame_path = frame_paths[index]

        image = cv2.imread(str(frame_path))

        if image is None:
            raise RuntimeError(
                f"이미지 로딩 실패: {frame_path}"
            )

        height, width = image.shape[:2]

        # 5. 원본 프레임 해상도 확인
        if (
            width != reference_width
            or height != reference_height
        ):
            raise RuntimeError(
                "기준 이미지와 현재 이미지의 해상도가 다릅니다."
            )

        # 6. 등록된 주차면 좌표 그리기
        for slot in parking_slots:

            polygon = np.array(
                slot["polygon"],
                dtype=np.int32
            )

            cv2.polylines(
                image,
                [polygon],
                True,
                SLOT_COLOR,
                5
            )

        # 7. 화면 크기 조정
        preview = cv2.resize(
            image,
            (VIEW_WIDTH, VIEW_HEIGHT)
        )

        # 8. 프레임 정보 표시
        status_bar = np.zeros(
            (50, VIEW_WIDTH, 3),
            dtype=np.uint8
        )

        text = (
            f"Frame: {index + 1}/{len(frame_paths)} | "
            f"{frame_path.name} | "
            f"Slots: {len(parking_slots)}"
        )

        cv2.putText(
            status_bar,
            text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1
        )

        # 9. 결과 화면 출력
        screen = np.vstack([
            preview,
            status_bar
        ])

        cv2.imshow(WINDOW_NAME, screen)

        # 10. 키보드 입력 처리
        key = cv2.waitKey(0) & 0xFF

        if key == ord("n"):

            index = min(
                index + 1,
                len(frame_paths) - 1
            )

        elif key == ord("p"):

            index = max(index - 1, 0)

        elif key == ord("f"):

            index = 0

        elif key == ord("l"):

            index = len(frame_paths) - 1

        elif key == ord("q"):

            break

    # 11. 프로그램 종료
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()