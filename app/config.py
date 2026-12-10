
from pathlib import Path


# ================= PROJECT PATHS =================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models/pothole_yolov8s.pt"

VIDEO_PATH = ROOT / "data/videos/testing/road_04.mp4"

OUTPUT_PATH = ROOT / "outputs/videos/visualized/road_04.mp4"

TESTING_DIR = ROOT / "data/videos/testing"
UPLOAD_DIR = ROOT / "data/videos/uploads"

CACHE_DIR = ROOT / "outputs/cache"
REPORT_DIR = ROOT / "outputs/reports"
SCREENSHOT_DIR = ROOT / "outputs/screenshots"


# ================= PROJECT INFORMATION =================

PROJECT_NAME = "RoadVision AI"
DEVELOPER_NAME = "Muhammad Ali"


# ================= MODEL SETTINGS =================

DEVICE = "cuda:0"

CONFIDENCE = 0.15
IMAGE_SIZE = 1280

DETECTION_MODE = "sahi"


# ================= SAHI SETTINGS =================

SLICE_HEIGHT = 640
SLICE_WIDTH = 640

OVERLAP_RATIO = 0.25


# ================= ROAD ROI SETTINGS =================

ENABLE_ROI = True

ROAD_ROIS = {

    # Stable aerial camera
    "road_01.mp4": [
        (0.00, 0.00),
        (0.12, 0.00),
        (1.00, 0.40),
        (1.00, 1.00),
        (0.65, 1.00),
        (0.00, 0.76)
    ],

    # Forward-facing rural road
    "road_02.mp4": [
        (0.28, 0.10),
        (0.55, 0.10),
        (1.00, 0.44),
        (1.00, 1.00),
        (0.00, 1.00),
        (0.00, 0.28)
    ],

    # Close-up vehicle wheel
    "road_03.mp4": None,

    # Changing drone perspective
    "road_04.mp4": None,

    # Stable vertical aerial road
    "road_05.mp4": [
        (0.36, 0.00),
        (0.64, 0.00),
        (0.64, 1.00),
        (0.36, 1.00)
    ],

    # Not yet inspected
    "road_06.mp4": None
}


def get_road_roi(video_path):

    if not ENABLE_ROI:
        return None

    video_path = Path(video_path)

    if video_path.resolve().parent != TESTING_DIR.resolve():
        return None

    return ROAD_ROIS.get(video_path.name)
