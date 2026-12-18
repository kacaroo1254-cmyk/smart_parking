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

REFERENCE_PATH = (
    FRAME_DIR / "DJI_0012_000000.jpg"
)

ANNOTATION_PATH = (
    ROOT_DIR
    / "data/datasets/dlp/annotations"
    / "DJI_0012_slots_merged_v2_draft.json"
)

VIEW_WIDTH = 1280
VIEW_HEIGHT = 720

ORB_FEATURES = 6000

MIN_MATCHES = 30
MIN_INLIERS = 25
MIN_INLIER_RATIO = 0.35

ORIGINAL_COLOR = (255, 255, 0)
CORRECTED_COLOR = (0, 255, 0)


def main():

    # 1. 주차면 데이터 로딩
    with ANNOTATION_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    deleted_ids = set(data.get("deleted_ids", []))

    slots = [
        slot
        for slot in data["parking_slots"]
        if slot["id"] not in deleted_ids
    ]

    print(f"사용 주차면: {len(slots)}")
    print(f"삭제 주차면: {len(deleted_ids)}")

    # 2. 기준 이미지 로딩
    reference = cv2.imread(str(REFERENCE_PATH))

    if reference is None:
        raise RuntimeError("기준 이미지 로딩 실패")

    reference_height, reference_width = reference.shape[:2]

    reference = cv2.resize(
        reference,
        (VIEW_WIDTH, VIEW_HEIGHT)
    )

    reference_gray = cv2.cvtColor(
        reference,
        cv2.COLOR_BGR2GRAY
    )

    # 3. ORB 특징점 추출기 생성
    orb = cv2.ORB_create(
        nfeatures=ORB_FEATURES
    )

    reference_kp, reference_des = orb.detectAndCompute(
        reference_gray,
        None
    )

    if reference_des is None:
        raise RuntimeError("기준 이미지 특징점 추출 실패")

    # 4. 특징점 매칭 객체 생성
    matcher = cv2.BFMatcher(
        cv2.NORM_HAMMING
    )

    # 5. 프레임 목록 로딩
    frame_paths = sorted(
        FRAME_DIR.glob("DJI_0012_*.jpg")
    )

    if not frame_paths:
        raise RuntimeError("프레임 이미지가 없습니다.")

    index = 0
    show_corrected = True

    # 6. 프레임 반복 처리
    while True:

        current = cv2.imread(
            str(frame_paths[index])
        )

        if current is None:
            raise RuntimeError("현재 이미지 로딩 실패")

        if current.shape[:2] != (
            reference_height,
            reference_width
        ):
            raise RuntimeError("프레임 해상도 불일치")

        current = cv2.resize(
            current,
            (VIEW_WIDTH, VIEW_HEIGHT)
        )

        gray = cv2.cvtColor(
            current,
            cv2.COLOR_BGR2GRAY
        )

        # 7. 현재 프레임 특징점 추출
        current_kp, current_des = orb.detectAndCompute(
            gray,
            None
        )

        # 8. 특징점 매칭
        good_matches = []

        if current_des is not None:

            matches = matcher.knnMatch(
                reference_des,
                current_des,
                k=2
            )

            for pair in matches:

                if len(pair) != 2:
                    continue

                m, n = pair

                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        homography = None
        inlier_count = 0
        inlier_ratio = 0.0

        # 9. Homography 계산
        if len(good_matches) >= MIN_MATCHES:

            source_points = np.float32([
                reference_kp[m.queryIdx].pt
                for m in good_matches
            ]).reshape(-1, 1, 2)

            target_points = np.float32([
                current_kp[m.trainIdx].pt
                for m in good_matches
            ]).reshape(-1, 1, 2)

            matrix, mask = cv2.findHomography(
                source_points,
                target_points,
                cv2.RANSAC,
                3.0
            )

            if mask is not None:

                inlier_count = int(mask.sum())

                inlier_ratio = (
                    inlier_count / len(good_matches)
                )

            # 10. 변환 결과 신뢰성 검사
            if (
                matrix is not None
                and np.isfinite(matrix).all()
                and inlier_count >= MIN_INLIERS
                and inlier_ratio >= MIN_INLIER_RATIO
            ):

                homography = matrix

        # 11. 주차면 Polygon 변환
        for slot in slots:

            polygon = np.array(
                slot["polygon"],
                dtype=np.float32
            )

            polygon[:, 0] *= (
                VIEW_WIDTH / reference_width
            )

            polygon[:, 1] *= (
                VIEW_HEIGHT / reference_height
            )

            polygon = polygon.reshape(-1, 1, 2)

            if show_corrected:

                if homography is None:
                    continue

                polygon = cv2.perspectiveTransform(
                    polygon,
                    homography
                )

                if slot.get("geometry_repaired"):

                    if slot.get("geometry_partial"):
                        color = (0, 165, 255)

                    else:
                        color = (0, 255, 0)

                else:
                    color = (255, 255, 0)

            else:
                color = ORIGINAL_COLOR

            if not np.isfinite(polygon).all():
                continue

            cv2.polylines(
                current,
                [polygon.astype(np.int32)],
                True,
                color,
                2
            )

        # 12. 결과 정보 생성
        mode = (
            "CORRECTED"
            if show_corrected
            else "ORIGINAL"
        )

        status = (
            "OK"
            if homography is not None
            else "FAILED"
        )

        message = (
            f"Frame: {index + 1}/{len(frame_paths)} | "
            f"Mode: {mode} | "
            f"Matches: {len(good_matches)} | "
            f"Inliers: {inlier_count} | "
            f"Status: {status}"
        )

        print(message)

        # 13. 상태 표시줄 출력
        status_bar = np.zeros(
            (50, VIEW_WIDTH, 3),
            dtype=np.uint8
        )

        cv2.putText(
            status_bar,
            message,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

        screen = np.vstack([
            current,
            status_bar
        ])

        # 14. 결과 화면 출력
        cv2.imshow(
            "Parking Slot Homography",
            screen
        )

        # 15. 키보드 조작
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

        elif key == ord("c"):
            show_corrected = not show_corrected

        elif key == ord("q"):
            break

    # 16. 프로그램 종료
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()