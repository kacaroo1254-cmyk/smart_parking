import json
from copy import deepcopy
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

ANNOTATION_DIR = (
    ROOT_DIR
    / "data/datasets/dlp/annotations"
)

INPUT_PATH = (
    ANNOTATION_DIR
    / "DJI_0012_000000_slots_proposals.json"
)

OUTPUT_PATH = (
    ANNOTATION_DIR
    / "DJI_0012_000000_slots_review_draft.json"
)

WINDOW_NAME = "Parking Slot Editor"

VIEW_WIDTH = 1280
VIEW_HEIGHT = 720

EMPTY_COLOR = (0, 255, 0)
OCCUPIED_COLOR = (0, 0, 255)
REVIEW_COLOR = (0, 165, 255)
SELECTED_COLOR = (0, 255, 255)


def main():

    # 1. 이미지 로딩
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise RuntimeError("이미지를 불러올 수 없습니다.")

    height, width = image.shape[:2]

    # 2. 기존 검수 데이터 또는 자동 등록 데이터 로딩
    source_path = (
        OUTPUT_PATH
        if OUTPUT_PATH.exists()
        else INPUT_PATH
    )

    with source_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    slots = data["parking_slots"]

    deleted_ids = data.get("deleted_ids", [])

    # 2-1. 삭제 복구용 원본 데이터 로딩
    with INPUT_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        original_data = json.load(file)

    original_slots = {
        slot["id"]: slot
        for slot in original_data["parking_slots"]
    }

    selected_id = None

    # 2-1. 실행 취소 및 재실행 이력
    undo_stack = []
    redo_stack = []

    def snapshot():

        return {
            "slots": deepcopy(slots),
            "deleted_ids": deepcopy(deleted_ids),
            "selected_id": selected_id
        }

    def record_history():

        undo_stack.append(snapshot())
        redo_stack.clear()

    def restore_history(history):

        nonlocal selected_id

        slots[:] = deepcopy(history["slots"])

        deleted_ids[:] = deepcopy(
            history["deleted_ids"]
        )

        selected_id = history["selected_id"]

    print(f"불러온 파일: {source_path.name}")
    print(f"전체 주차면: {len(slots)}")

    # 3. 화면 표시용 이미지 생성
    preview = cv2.resize(
        image,
        (VIEW_WIDTH, VIEW_HEIGHT)
    )

    scale_x = VIEW_WIDTH / width
    scale_y = VIEW_HEIGHT / height

    # 4. 선택된 주차면 검색
    def get_selected():

        return next(
            (
                slot for slot in slots
                if slot["id"] == selected_id
            ),
            None
        )

    # 5. 선택된 주차면 정보 출력
    def print_selected():

        slot = get_selected()

        if slot is None:
            return

        print("-" * 40)
        print(f"ID: {slot['id']}")
        print(f"상태: {slot['state']}")
        print(f"신뢰도: {slot['confidence']}")
        print(f"검수 사유: {slot['review_reasons']}")
        print(f"검수 상태: {slot['review_status']}")

    # 6. 마우스 클릭 이벤트 처리
    def mouse_callback(event, x, y, flags, param):

        nonlocal selected_id

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if y >= VIEW_HEIGHT:
            return

        original_x = x / scale_x
        original_y = y / scale_y

        candidates = []

        for slot in slots:

            polygon = np.array(
                slot["polygon"],
                dtype=np.int32
            )

            distance = cv2.pointPolygonTest(
                polygon,
                (original_x, original_y),
                False
            )

            if distance >= 0:
                candidates.append(slot["id"])

        if not candidates:
            selected_id = None
            return

        # 중복 영역은 다시 클릭하여 선택 변경
        candidates.sort()

        if selected_id in candidates:

            index = candidates.index(selected_id)
            selected_id = candidates[
                (index + 1) % len(candidates)
            ]

        else:
            selected_id = candidates[0]

        print_selected()

    cv2.namedWindow(WINDOW_NAME)

    cv2.setMouseCallback(
        WINDOW_NAME,
        mouse_callback
    )

    # 7. 편집 반복 처리
    while True:

        canvas = preview.copy()

        # 8. 전체 주차면 시각화
        for slot in slots:

            polygon = np.array(
                slot["polygon"],
                dtype=np.float32
            )

            polygon[:, 0] *= scale_x
            polygon[:, 1] *= scale_y

            polygon = polygon.astype(np.int32)

            if slot["id"] == selected_id:
                color = SELECTED_COLOR
                thickness = 3

            elif (
                slot["review_reasons"]
                and slot["review_status"] != "reviewed"
            ):
                color = REVIEW_COLOR
                thickness = 2

            elif slot["state"] == "empty":
                color = EMPTY_COLOR
                thickness = 1

            else:
                color = OCCUPIED_COLOR
                thickness = 1

            cv2.polylines(
                canvas,
                [polygon],
                True,
                color,
                thickness
            )

            # 9. 선택된 주차면 ID 표시
            if slot["id"] == selected_id:

                center = polygon.mean(
                    axis=0
                ).astype(int)

                cv2.putText(
                    canvas,
                    f"ID:{slot['id']}",
                    tuple(center),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    SELECTED_COLOR,
                    1
                )

        # 10. 검수 현황 출력
        reviewed_count = sum(
            slot["review_status"] == "reviewed"
            for slot in slots
        )

        pending_count = sum(
            bool(slot["review_reasons"])
            and slot["review_status"] != "reviewed"
            for slot in slots
        )

        status_bar = np.zeros(
            (50, VIEW_WIDTH, 3),
            dtype=np.uint8
        )

        status_text = (
            f"Total: {len(slots)} | "
            f"Reviewed: {reviewed_count} | "
            f"Priority Pending: {pending_count} | "
            f"Selected: {selected_id}"
        )

        cv2.putText(
            status_bar,
            status_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1
        )

        screen = np.vstack([
            canvas,
            status_bar
        ])

        cv2.imshow(WINDOW_NAME, screen)

        key = cv2.waitKey(20) & 0xFF

        slot = get_selected()

        # 11. 다음 집중 검수 대상 선택
        if key == ord("n"):

            pending = [
                item["id"]
                for item in slots
                if item["review_reasons"]
                and item["review_status"] != "reviewed"
            ]

            if not pending:
                print("남은 집중 검수 대상이 없습니다.")
                continue

            pending.sort()

            if selected_id in pending:

                index = pending.index(selected_id)

                selected_id = pending[
                    (index + 1) % len(pending)
                ]

            else:
                selected_id = pending[0]

            print_selected()

        # 12. 빈 주차면으로 변경
        elif key == ord("e") and slot:

            if slot["state"] != "empty":
                record_history()

                slot["state"] = "empty"
                slot["review_status"] = "unreviewed"

        # 13. 점유 주차면으로 변경
        elif key == ord("o") and slot:

            if slot["state"] != "occupied":
                record_history()

                slot["state"] = "occupied"
                slot["review_status"] = "unreviewed"

        # 14. 검수 완료 처리
        elif key == ord("v") and slot:

            if slot["review_status"] != "reviewed":
                record_history()

                slot["review_status"] = "reviewed"

                print(f"검수 완료: ID {slot['id']}")

        # 15. 주차면 삭제
        elif key == ord("d") and slot:

            record_history()

            deleted_ids.append(slot["id"])

            slots.remove(slot)

            print(f"삭제 완료: ID {selected_id}")

            selected_id = None

        # 15-1. 실행 취소 (Undo)
        elif key == ord("u"):

            if undo_stack:

                redo_stack.append(snapshot())

                previous = undo_stack.pop()

                restore_history(previous)

                print("Undo 완료")

            else:
                print("취소할 작업이 없습니다.")

        # 15-2. 다시 실행 (Redo)
        elif key == ord("y"):

            if redo_stack:

                undo_stack.append(snapshot())

                next_state = redo_stack.pop()

                restore_history(next_state)

                print("Redo 완료")

            else:
                print("다시 실행할 작업이 없습니다.")

        # 15-3. 저장된 삭제 이력 복구
        elif key == ord("b"):

            if not deleted_ids:
                print("복구할 주차면이 없습니다.")
                continue

            restore_id = deleted_ids[-1]

            original_slot = original_slots.get(
                restore_id
            )

            if original_slot is None:
                print("원본 주차면을 찾을 수 없습니다.")
                continue

            if any(
                item["id"] == restore_id
                for item in slots
            ):
                print("이미 복구된 주차면입니다.")
                continue

            # 복구 작업도 실행 취소할 수 있도록 기록
            record_history()

            restored_slot = deepcopy(original_slot)

            restored_slot["review_status"] = "unreviewed"

            slots.append(restored_slot)

            deleted_ids.pop()

            selected_id = restore_id

            print(f"이전 삭제 주차면 복구: ID {restore_id}")

        # 16. 편집 결과 저장
        elif key == ord("s"):

            data["parking_slots"] = slots
            data["total_slots"] = len(slots)
            data["deleted_ids"] = deleted_ids

            data["review_stage"] = "draft"

            temp_path = OUTPUT_PATH.with_suffix(".tmp")

            with temp_path.open(
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    data,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            temp_path.replace(OUTPUT_PATH)

            print(f"저장 완료: {OUTPUT_PATH}")

        # 17. 프로그램 종료
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()