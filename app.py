
import cv2

from config.paths import VIDEO_PATH
from vision.sources.camera import Camera, FrameKind


def main():
    camera = Camera(VIDEO_PATH)

    try:
        camera.open()

        while True:
            result = camera.read()

            if result.kind == FrameKind.EOF:
                print("영상 재생 종료")
                break

            if result.kind == FrameKind.ERROR:
                print("영상 읽기 오류")
                break

            cv2.imshow("Smart Parking", result.frame)

            if cv2.waitKey(30) & 0xFF == ord("q"):
                break

    except (RuntimeError, cv2.error) as e:
        print(f"영상 처리 오류: {e}")

    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
