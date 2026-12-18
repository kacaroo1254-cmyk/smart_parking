from pathlib import Path
from collections import Counter
from time import perf_counter
import xml.etree.ElementTree as ET

import cv2


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data/datasets/dlp/raw"

VIDEO_PATH = DATA_DIR / "DJI_0012.MOV"
XML_PATH = DATA_DIR / "DJI_0012_data.xml"


def analyze_video() -> dict:

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    try:
        if not cap.isOpened():
            raise RuntimeError("영상을 열 수 없습니다.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        return {
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration": frame_count / fps if fps > 0 else 0
        }

    finally:
        cap.release()


def analyze_xml() -> dict:

    frame_count = 0
    missing_frames = 0
    non_increasing_frames = 0

    first_frame = None
    last_frame = None

    first_timestamp = None
    last_timestamp = None

    object_counts = Counter()
    unique_objects = set()

    start = perf_counter()

    with XML_PATH.open("rb") as file:

        context = ET.iterparse(
            file,
            events=("start", "end")
        )

        _, root = next(context)

        for event, element in context:

            if event != "end" or element.tag != "frame":
                continue

            frame_id = int(element.attrib["id"])
            timestamp = float(element.attrib["timestamp"])

            if first_frame is None:
                first_frame = frame_id
                first_timestamp = timestamp

            if last_frame is not None:

                if frame_id > last_frame + 1:
                    missing_frames += frame_id - last_frame - 1

                elif frame_id <= last_frame:
                    non_increasing_frames += 1

            last_frame = frame_id
            last_timestamp = timestamp

            frame_count += 1

            for trajectory in element.findall("trajectory"):

                object_id = trajectory.attrib["id"]
                object_type = trajectory.attrib["type"]

                object_counts[object_type] += 1

                unique_objects.add(object_id)

            # 처리한 프레임을 메모리에서 제거
            root.remove(element)
            element.clear()

            if frame_count % 1000 == 0:
                print(f"Processed: {frame_count:,} frames")

    return {
        "frame_count": frame_count,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "first_timestamp": first_timestamp,
        "last_timestamp": last_timestamp,
        "missing_frames": missing_frames,
        "non_increasing_frames": non_increasing_frames,
        "object_counts": dict(object_counts),
        "unique_objects": len(unique_objects),
        "elapsed_time": perf_counter() - start
    }


def main():

    print("=" * 60)
    print("DLP Dataset Analysis")
    print("=" * 60)

    video = analyze_video()

    print("\n[Video]")

    for key, value in video.items():
        print(f"{key}: {value}")

    print("\n[XML Analysis]")

    annotation = analyze_xml()

    print("\n[Annotation Result]")

    for key, value in annotation.items():
        print(f"{key}: {value}")

    print("\n[Frame Comparison]")

    print("Video Frames:", video["frame_count"])
    print("XML Frames:", annotation["frame_count"])

    print(
        "Frame Count Match:",
        video["frame_count"] == annotation["frame_count"]
    )


if __name__ == "__main__":
    main()