from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]

VIDEO_PATH = ROOT_DIR / "data/datasets/dlp/raw/DJI_0012.MOV"
XML_PATH = ROOT_DIR / "data/datasets/dlp/raw/DJI_0012_data.xml"


def read_first_annotation():

    with XML_PATH.open("rb") as file:

        for event, element in ET.iterparse(
            file,
            events=("end",)
        ):

            if element.tag == "frame":
                return element

    raise RuntimeError("프레임 어노테이션이 없습니다.")


def main():

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    try:
        ret, frame = cap.read()

        if not ret or frame is None:
            raise RuntimeError("프레임 읽기 실패")

        annotation = read_first_annotation()

        print("Frame ID:", annotation.get("id"))

        count = 0

        for trajectory in annotation.findall("trajectory"):

            if trajectory.get("type") != "Car":
                continue

            corners = (
                "front_left",
                "front_right",
                "rear_right",
                "rear_left"
            )

            polygon = np.array([
                (
                    float(trajectory.attrib[f"{corner}_x"]),
                    float(trajectory.attrib[f"{corner}_y"])
                )
                for corner in corners
            ])

            points = np.rint(polygon).astype(np.int32)

            cv2.polylines(
                frame,
                [points],
                True,
                (0, 255, 0),
                3
            )

            count += 1

        print("Annotated Cars:", count)

        preview = cv2.resize(frame, (1280, 720))

        cv2.imshow("DLP Ground Truth Preview", preview)
        cv2.waitKey(0)

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()