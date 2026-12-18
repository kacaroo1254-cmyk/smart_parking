import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# ==========================================
# 경로 및 환경 설정
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

FRAME_DIR = (
    ROOT_DIR
    / "data/datasets/dlp/frames"
)

ANNOTATION_DIR = (
    ROOT_DIR
    / "data/datasets/dlp/annotations"
)

MODEL_PATH = (
    ROOT_DIR
    / "models/parking_slot/parking_lot.pt"
)

REFERENCE_PATH = (
    FRAME_DIR / "DJI_0012_000000.jpg"
)

ANNOTATION_PATH = (
    ANNOTATION_DIR
    / "DJI_0012_000000_slots_review_draft.json"
)

OUTPUT_PATH = (
    ANNOTATION_DIR
    / "DJI_0012_multiframe_observations.json"
)

FRAME_NAMES = [
    "DJI_0012_000000.jpg",
    "DJI_0012_005951.jpg",
    "DJI_0012_011308.jpg"
]

VIEW_WIDTH = 1280
VIEW_HEIGHT = 720

CONFIDENCE = 0.25
IMAGE_SIZE = 1280

ORB_FEATURES = 6000

MIN_INLIERS = 25
MIN_INLIER_RATIO = 0.35

REFERENCE_COLOR = (255, 255, 0)
OBSERVATION_COLOR = (0, 255, 0)
BOUNDARY_COLOR = (0, 165, 255)


def main():

    # 1. 편집된 주차면 데이터 로딩
    with ANNOTATION_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        reference_data = json.load(file)

    deleted_ids = set(
        reference_data.get("deleted_ids", [])
    )

    reference_slots = [
        slot
        for slot in reference_data["parking_slots"]
        if slot["id"] not in deleted_ids
    ]

    # 2. 기준 이미지 로딩
    reference = cv2.imread(str(REFERENCE_PATH))

    if reference is None:
        raise RuntimeError("기준 이미지 로딩 실패")

    height, width = reference.shape[:2]

    reference_view = cv2.resize(
        reference,
        (VIEW_WIDTH, VIEW_HEIGHT)
    )

    reference_gray = cv2.cvtColor(
        reference_view,
        cv2.COLOR_BGR2GRAY
    )

    # 3. ORB 특징점 추출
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

    # 5. YOLO 모델 로딩
    model = YOLO(str(MODEL_PATH))

    # 6. 좌표 변환용 스케일 행렬 생성
    scale_matrix = np.array([
        [VIEW_WIDTH / width, 0, 0],
        [0, VIEW_HEIGHT / height, 0],
        [0, 0, 1]
    ], dtype=np.float64)

    inverse_scale = np.linalg.inv(scale_matrix)

    observations = []

    # 7. 여러 프레임에 대한 반복 처리
    for frame_name in FRAME_NAMES:

        print("=" * 50)
        print(f"Processing: {frame_name}")

        image = cv2.imread(
            str(FRAME_DIR / frame_name)
        )

        if image is None:
            print("이미지 로딩 실패")
            continue

        if image.shape[:2] != (height, width):
            print("이미지 해상도 불일치")
            continue

        # 8. 현재 프레임 특징점 추출
        preview = cv2.resize(
            image,
            (VIEW_WIDTH, VIEW_HEIGHT)
        )

        gray = cv2.cvtColor(
            preview,
            cv2.COLOR_BGR2GRAY
        )

        current_kp, current_des = orb.detectAndCompute(
            gray,
            None
        )

        if current_des is None:
            print("특징점 추출 실패")
            continue

        # 9. 특징점 매칭
        good_matches = []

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

        if len(good_matches) < 30:
            print("특징점 매칭 부족")
            continue

        # 10. 현재 → 기준 좌표 변환
        source_points = np.float32([
            current_kp[m.trainIdx].pt
            for m in good_matches
        ]).reshape(-1, 1, 2)

        target_points = np.float32([
            reference_kp[m.queryIdx].pt
            for m in good_matches
        ]).reshape(-1, 1, 2)

        matrix, mask = cv2.findHomography(
            source_points,
            target_points,
            cv2.RANSAC,
            3.0
        )

        if matrix is None or mask is None:
            print("Homography 계산 실패")
            continue

        inlier_count = int(mask.sum())

        inlier_ratio = (
            inlier_count / len(good_matches)
        )

        if (
            not np.isfinite(matrix).all()
            or inlier_count < MIN_INLIERS
            or inlier_ratio < MIN_INLIER_RATIO
        ):
            print("Homography 신뢰성 검사 실패")
            continue

        # 11. 원본 해상도 좌표 변환 행렬 계산
        full_matrix = (
            inverse_scale
            @ matrix
            @ scale_matrix
        )

        # 12. 주차면 탐지
        result = model.predict(
            source=image,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            max_det=1000,
            device="cpu",
            verbose=False
        )[0]

        frame_observations = []

        # 13. 탐지 좌표 추출 및 변환
        for box in result.boxes:

            x1, y1, x2, y2 = (
                box.xyxy[0].tolist()
            )

            polygon = np.array([
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2]
            ], dtype=np.float32)

            transformed = cv2.perspectiveTransform(
                polygon.reshape(-1, 1, 2),
                full_matrix
            ).reshape(-1, 2)

            if not np.isfinite(transformed).all():
                continue

            # 14. 이미지 경계 여부 검사
            is_boundary = (
                x1 <= 2
                or y1 <= 2
                or x2 >= width - 3
                or y2 >= height - 3
            )

            record = {
                "source_frame": frame_name,
                "polygon": transformed.round(2).tolist(),
                "confidence": round(
                    float(box.conf.item()), 4
                ),
                "predicted_state": result.names[
                    int(box.cls.item())
                ],
                "image_boundary": bool(is_boundary)
            }

            frame_observations.append(record)

        observations.extend(frame_observations)

        # 15. 프레임별 결과 출력
        print(f"Matches: {len(good_matches)}")
        print(f"Inliers: {inlier_count}")
        print(f"Inlier Ratio: {inlier_ratio:.2%}")
        print(f"Observations: {len(frame_observations)}")

        # 16. 기준 이미지 위에 좌표 표시
        canvas = reference_view.copy()

        for slot in reference_slots:

            polygon = np.array(
                slot["polygon"],
                dtype=np.float32
            )

            polygon[:, 0] *= VIEW_WIDTH / width
            polygon[:, 1] *= VIEW_HEIGHT / height

            cv2.polylines(
                canvas,
                [polygon.astype(np.int32)],
                True,
                REFERENCE_COLOR,
                1
            )

        for record in frame_observations:

            polygon = np.array(
                record["polygon"],
                dtype=np.float32
            )

            polygon[:, 0] *= VIEW_WIDTH / width
            polygon[:, 1] *= VIEW_HEIGHT / height

            color = (
                BOUNDARY_COLOR
                if record["image_boundary"]
                else OBSERVATION_COLOR
            )

            cv2.polylines(
                canvas,
                [polygon.astype(np.int32)],
                True,
                color,
                2
            )

        # 17. 비교 결과 출력
        cv2.imshow(
            "Multi-frame Parking Slot Observation",
            canvas
        )

        print("아무 키나 눌러 다음 프레임으로 이동")

        key = cv2.waitKey(0) & 0xFF

        if key == ord("q"):
            break

    # 18. 통합 전 관측 데이터 저장
    output = {
        "reference_image": REFERENCE_PATH.name,
        "width": width,
        "height": height,
        "reference_slot_count": len(reference_slots),
        "observation_count": len(observations),
        "observations": observations
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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

    print("=" * 50)
    print(f"전체 관측 수: {len(observations)}")
    print(f"저장 경로: {OUTPUT_PATH}")

    # 19. 프로그램 종료
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()