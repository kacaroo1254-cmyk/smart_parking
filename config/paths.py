
from pathlib import Path


# 프로젝트 최상위 경로
BASE_DIR = Path(__file__).resolve().parent.parent

# 주요 디렉터리
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
VIDEO_DIR = BASE_DIR / "videos"

# 데이터 관리 디렉터리
CONFIG_DIR = DATA_DIR / "config"
RUNTIME_DIR = DATA_DIR / "runtime"
HISTORY_DIR = DATA_DIR / "history"

# 영상 파일
VIDEO_PATH = VIDEO_DIR / "parking.mp4"

# AI 모델 파일
MODEL_PATH = MODEL_DIR / "yolo26n.pt"

# JSON 파일
PARKING_SLOTS_PATH = CONFIG_DIR / "parking_slots.json"
PARKING_STATUS_PATH = RUNTIME_DIR / "parking_status.json"
