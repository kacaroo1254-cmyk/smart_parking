import cv2
from vision.camera import Camera


def main():
    camera = Camera("videos/parking.mp4")

    try:
        if not camera.open():
            print("영상 연결 실패")
            return

        while camera.is_opened():
            ret, frame = camera.read()

            if not ret:
                break

            cv2.imshow("Smart Parking", frame)

            if cv2.waitKey(30) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()