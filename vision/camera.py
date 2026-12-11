import cv2


class Camera:

    def __init__(self, source):
        """
        생성자와 같은 역할
        self._source --> videos/parking.mp4
        변수명 앞에 _를 붙인 이유는 클래스 내부에서 사용하는 속성을 나타내는 관례
        java에서 private과 비슷한 의도로 사용하지만 실제 외부 접근을 강제로 차단하지는 않는다.
         """
        self._source = source
        self._capture = None

    def open(self):
        """
        기존 OpenCV 영상 코드를 Camera 클래스 내부로 옮긴 것
        self.release()를 먼저 호출하는 이유는 이미 연결된 영상이 있따면 기존 자원을 해제하기 위해서이다.
        이제 외부에서 camera.open()만 호출하면 됨
        """
        self.release()
        self._capture = cv2.VideoCapture(self._source)
        return self.is_opened()

    def read(self):
        """
        프레임 읽기 - read()
        영상이 정상적으로 연결되어 있을때만 프레임을 읽도록 구현
        ex) ret, frame = camera.read()
        ret은 읽기 성공여부, frame은 읽어온 이미지 데이터
        """
        if not self.is_opened():
            return False, None

        return self._capture.read()

    def is_opened(self):
        """
        is_opened()은 영상 연결을 확인한다.
        """
        return (
            self._capture is not None
            and self._capture.isOpened()
        )

    def release(self):
        """
        영상 자원 해제후 내부 상태까지 초기화
        """
        if self._capture is not None:
            self._capture.release()
            self._capture = None