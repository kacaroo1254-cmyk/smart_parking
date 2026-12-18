from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data/datasets/dlp"

VIDEO_PATH = DATA_DIR / "raw/DJI_0012.MOV"
OUTPUT_DIR = DATA_DIR / "frames"

SAMPLE_COUNT = 20
JPEG_QUALITY = 95


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    start = perf_counter()

    try:
        if not cap.isOpened():
            raise RuntimeError("영상을 열 수 없습니다.")

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            raise RuntimeError("유효한 프레임이 없습니다.")

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            min(SAMPLE_COUNT, total_frames),
            dtype=int
        )

        saved_count = 0

        for frame_index in frame_indices:

            if not cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(frame_index)
            ):
                raise RuntimeError("프레임 이동 실패")

            ret, frame = cap.read()

            if not ret or frame is None:
                raise RuntimeError(
                    f"Frame {frame_index} 읽기 실패"
                )

            output_path = OUTPUT_DIR / (
                f"DJI_0012_{frame_index:06d}.jpg"
            )

            if output_path.exists():
                print(f"Skipped: {output_path.name}")
                continue

            success = cv2.imwrite(
                str(output_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            if not success:
                raise RuntimeError("이미지 저장 실패")

            saved_count += 1

            print(f"Saved: {output_path.name}")

        print("=" * 50)
        print("Total Frames:", total_frames)
        print("Extracted Frames:", saved_count)
        print(f"Elapsed: {perf_counter() - start:.2f}s")

    finally:
        cap.release()


if __name__ == "__main__":
    main()