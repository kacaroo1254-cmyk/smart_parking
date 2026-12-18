import json
from pathlib import Path

import cv2
import numpy as np


# ==========================================
# 경로 및 환경 설정
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

IMAGE_PATH = (
    ROOT_DIR
    / "data/datasets/dlp/frames/DJI_0012_000000.jpg"
)

OUTPUT_PATH = (
    ROOT_DIR
    / "data/datasets/dlp/annotations"
    / "DJI_0012_000000_slots_roi.json"
)

WINDOW_NAME = "Parking Slot Labeling"

EMPTY_COLOR = (0, 255, 0)
OCCUPIED_COLOR = (0, 0, 255)
POINT_COLOR = (0, 255, 255)


def main():

    # 1. 이미지 로딩
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise RuntimeError("이미지를 불러올 수 없습니다.")

    height, width = image.shape[:2]

    # 2. 검증 영역(ROI) 선택
    preview = cv2.resize(image, (1280, 720))

    rx, ry, rw, rh = cv2.selectROI(
        "Select ROI",
        preview,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyWindow("Select ROI")

    if rw == 0 or rh == 0:
        return

    # 3. 원본 이미지 좌표로 변환
    x1 = round(rx * width / 1280)
    y1 = round(ry * height / 720)
    x2 = round((rx + rw) * width / 1280)
    y2 = round((ry + rh) * height / 720)

    crop = image[y1:y2, x1:x2]
    crop_height, crop_width = crop.shape[:2]

    # 4. 선택 영역 화면 크기 조정
    scale = min(
        1280 / crop_width,
        720 / crop_height
    )

    view_width = max(1, round(crop_width * scale))
    view_height = max(1, round(crop_height * scale))

    view = cv2.resize(
        crop,
        (view_width, view_height)
    )

    # 5. 라벨링 데이터 초기화
    points = []
    slots = []

    # 6. 마우스 이벤트 처리
    def mouse_callback(event, x, y, flags, param):

        if event == cv2.EVENT_LBUTTONDOWN:

            if len(points) < 4:
                points.append((x, y))

    cv2.namedWindow(WINDOW_NAME)

    cv2.setMouseCallback(
        WINDOW_NAME,
        mouse_callback
    )

    # 7. 라벨링 반복 처리
    while True:

        canvas = view.copy()

        # 8. 등록된 주차면 그리기
        for slot in slots:

            polygon = np.array(
                slot["points"],
                dtype=np.int32
            )

            color = (
                EMPTY_COLOR
                if slot["state"] == "empty"
                else OCCUPIED_COLOR
            )

            cv2.polylines(
                canvas,
                [polygon],
                True,
                color,
                2
            )

            center = polygon.mean(axis=0).astype(int)

            cv2.putText(
                canvas,
                str(slot["id"]),
                tuple(center),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        # 9. 선택 중인 꼭짓점 그리기
        for point in points:

            cv2.circle(
                canvas,
                point,
                4,
                POINT_COLOR,
                -1
            )

        if len(points) >= 2:

            cv2.polylines(
                canvas,
                [np.array(points, dtype=np.int32)],
                len(points) == 4,
                POINT_COLOR,
                2
            )

        # 10. 화면 출력
        cv2.imshow(WINDOW_NAME, canvas)

        key = cv2.waitKey(20) & 0xFF

        # 11. 주차면 등록
        if key in (ord("e"), ord("o")):

            if len(points) != 4:
                print("꼭짓점 4개를 선택해 주세요.")
                continue

            hull = cv2.convexHull(
                np.array(points, dtype=np.int32)
            )

            if len(hull) != 4:
                print("유효한 사각형이 아닙니다.")
                continue

            state = (
                "empty"
                if key == ord("e")
                else "occupied"
            )

            slots.append({
                "id": len(slots) + 1,
                "points": hull.reshape(-1, 2).tolist(),
                "state": state
            })

            points.clear()

            print(f"등록된 주차면: {len(slots)}")

        # 12. 마지막 작업 취소
        elif key == ord("u"):

            if points:
                points.pop()

            elif slots:
                slots.pop()

        # 13. 선택 중인 꼭짓점 초기화
        elif key == ord("r"):
            points.clear()

        # 14. JSON 데이터 저장
        elif key == ord("s"):

            if points:
                print("선택 중인 주차면을 등록하거나 취소해 주세요.")
                continue

            if not slots:
                print("등록된 주차면이 없습니다.")
                continue

            annotations = []

            for slot in slots:

                polygon = [
                    [
                        round(x * crop_width / view_width) + x1,
                        round(y * crop_height / view_height) + y1
                    ]
                    for x, y in slot["points"]
                ]

                annotations.append({
                    "id": slot["id"],
                    "polygon": polygon,
                    "state": slot["state"]
                })

            output = {
                "image": IMAGE_PATH.name,
                "width": width,
                "height": height,
                "roi": [x1, y1, x2, y2],
                "parking_slots": annotations
            }

            OUTPUT_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            try:
                with OUTPUT_PATH.open(
                    "x",
                    encoding="utf-8"
                ) as file:

                    json.dump(
                        output,
                        file,
                        ensure_ascii=False,
                        indent=4
                    )

            except FileExistsError:
                print("기존 JSON 파일이 존재합니다.")
                print("기존 파일은 덮어쓰지 않습니다.")
                continue

            print(f"저장 완료: {OUTPUT_PATH}")
            break

        # 15. 프로그램 종료
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()