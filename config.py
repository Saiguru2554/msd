from pathlib import Path

import cv2

# ==========================================================
# PROJECT PATHS
# ==========================================================

ROOT_DIR = Path(__file__).resolve().parent

MODELS_DIR = ROOT_DIR / "models"

FACE_MODEL = MODELS_DIR / "face" / "face_landmarker.task"
HAND_MODEL = MODELS_DIR / "hand" / "hand_landmarker.task"

SCRFD_MODEL = MODELS_DIR / "face" / "scrfd_2.5g_bnkps.onnx"

YOLO_MODEL = ROOT_DIR / "yolo11n.pt"

# ==========================================================
# CAMERA
# ==========================================================

CAMERA_SOURCE = 0

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

WINDOW_NAME = "Driver Monitoring System"

# ==========================================================
# FACE DETECTION
# ==========================================================

FACE_CONFIDENCE = 0.55

MAX_FACES = 5

MAX_MISSED_FRAMES = 3

# ==========================================================
# DRIVER DISTANCE ESTIMATION
# ==========================================================

CAMERA_FOCAL_LENGTH = 750

AVERAGE_FACE_WIDTH_CM = 15

# ==========================================================
# DRIVER SELECTION
# ==========================================================

HAND_FACE_DISTANCE = 180

PHONE_HAND_DISTANCE = 90

PHONE_FACE_DISTANCE = 130

# ==========================================================
# EYE / DROWSINESS
# ==========================================================

EAR_THRESHOLD = 0.23

EAR_EMA_ALPHA = 0.35

MIN_BLINK_FRAMES = 2

BLINK_COOLDOWN_FRAMES = 8

DROWSY_FRAME_LIMIT = 10

# ==========================================================
# YAWNING
# ==========================================================

MAR_THRESHOLD = 0.60

MAR_EMA_ALPHA = 0.35

YAWN_FRAME_LIMIT = 6

# ==========================================================
# HEAD POSE
# ==========================================================

HEAD_YAW_THRESHOLD = 20

HEAD_POSE_EMA_ALPHA = 0.30

YAW_EMA_ALPHA = 0.30

PITCH_EMA_ALPHA = 0.30

ROLL_EMA_ALPHA = 0.30

BBOX_EMA_ALPHA = 0.3
TRACKING_DISTANCE = 120          # Maximum pixel distance to associate a face with an existing track
TRACKING_MAX_MISSING = 15

LOOK_AWAY_FRAME_LIMIT = 5

# ==========================================================
# PHONE DETECTION
# ==========================================================

PHONE_CONFIDENCE = 0.35

PHONE_FRAME_LIMIT = 5

# ==========================================================
# TRACKER
# ==========================================================

TRACKING_DISTANCE = 120

TRACKING_MAX_MISSING = 20

# ==========================================================
# DRAWING
# ==========================================================

FONT = cv2.FONT_HERSHEY_SIMPLEX

STATUS_FONT = cv2.FONT_HERSHEY_DUPLEX

FONT_SCALE = 0.60

STATUS_SCALE = 0.80

THICKNESS = 2

# ==========================================================
# COLORS (BGR)
# ==========================================================

WHITE = (255, 255, 255)

GREEN = (0, 255, 0)

RED = (0, 0, 255)

YELLOW = (0, 255, 255)

ORANGE = (0, 165, 255)

BLUE = (255, 0, 0)

CYAN = (255, 255, 0)

MAGENTA = (255, 0, 255)

# ==========================================================
# STATUS COLORS
# ==========================================================

STATUS_COLORS = {
    "SAFE": GREEN,
    "PHONE USAGE": ORANGE,
    "LOOKING AWAY": YELLOW,
    "YAWNING": CYAN,
    "DROWSY": RED,
    "DRIVER ABSENT": MAGENTA
}