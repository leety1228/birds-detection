"""Configuration constants for the bird detection system."""

import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
SNAPSHOT_DIR = os.path.join(OUTPUT_DIR, "snapshots")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# --- Model ---
DEFAULT_MODEL = "yolov8m.pt"
MODEL_PATH = os.path.join(MODEL_DIR, DEFAULT_MODEL)
CONFIDENCE_THRESHOLD = 0.5
IOU_THRESHOLD = 0.45
INPUT_SIZE = 640

# --- COCO class mapping ---
BIRD_COCO_CLASS_ID = 14

# --- Video ---
VIDEO_FRAME_SKIP = 3
CAMERA_INDEX = 0

# --- Alerts ---
ALERT_COOLDOWN_SECONDS = 5
ALERT_SOUND_ENABLED = False
ALERT_SOUND_FILE = os.path.join(BASE_DIR, "assets", "alert.wav")

# --- Power-line heuristic ---
# Birds on wires tend to appear in the upper 60% of the frame
POWERLINE_Y_MAX_RATIO = 0.6
