from pathlib import Path

import cv2

# ==========================================================
# PROJECT PATHS
# ==========================================================
ROOT_DIR = Path(__file__).resolve().parent
MSD_DIR = ROOT_DIR.parent
MODELS_DIR = ROOT_DIR / "models"

FACE_MODEL = MODELS_DIR / "face" / "face_landmarker.task"
HAND_MODEL = MODELS_DIR / "hand" / "hand_landmarker.task"
SCRFD_MODEL = MODELS_DIR / "face" / "scrfd_2.5g_bnkps.onnx"
YOLO_MODEL = MSD_DIR / "yolo11n.pt"

# ==========================================================
# CAMERA
# ==========================================================
CAMERA_SOURCE = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_TARGET_FPS = 30
# Keep the OS/driver frame buffer at 1 so we always process the newest frame
# instead of a stale queued one (reduces detection lag behind real motion).
CAMERA_BUFFER_SIZE = 1
# A live camera occasionally drops a single frame; that must never crash or
# silently exit the monitoring loop. Only treat the camera as disconnected
# after this many *consecutive* failed reads (~1s at 30fps).
CAMERA_MAX_CONSECUTIVE_FAILURES = 30
WINDOW_NAME = "Driver Monitoring System"

# ==========================================================
# SCRFD FACE DETECTOR
# ==========================================================
FACE_CONFIDENCE = 0.50
MAX_FACES = 5

# ==========================================================
# FACE TRACKER
# ==========================================================
TRACKER_EMA_ALPHA = 0.70
TRACKER_IOU_THRESH = 0.30
TRACKING_MAX_MISSING = 10
MIN_FACE_SIZE = 35
MAX_FACE_ASPECT_RATIO = 3.0

# A raw detection must be seen this many times before it is "confirmed" and
# exposed to the rest of the pipeline (driver selection, dashboard, etc).
# This is the main defense against one-frame false positives (glare, motion
# blur, background clutter that briefly looks face-like). Higher = fewer
# false detections but slower to acquire a genuinely new face.
MIN_HITS_TO_CONFIRM = 3

# ==========================================================
# DRIVER DISTANCE ESTIMATION
# ==========================================================
CAMERA_FOCAL_LENGTH = 500.0
KNOWN_FACE_WIDTH_CM = 14.0

# ==========================================================
# DRIVER SELECTION
# ==========================================================
DRIVER_REGION_X_RATIO = 0.25
DRIVER_REGION_Y_RATIO = 0.45
DRIVER_SWITCH_THRESHOLD = 0.10

# ==========================================================
# MEDIAPIPE FACE LANDMARKER
# ==========================================================
MP_DETECTION_CONF = 0.50
MP_TRACKING_CONF = 0.50
FACE_CROP_PADDING = 1.25

# ==========================================================
# OCCUPANT MANAGER
# ==========================================================
CALIBRATION_FRAMES = 30
MIN_CONFIDENCE = 0.40
STEERING_WHEEL_ROI = (
    0.00,
    0.50,
    0.50,
    1.00,
)

# ==========================================================
# HEAD POSE
# ==========================================================
HEADPOSE_SMOOTHING_ALPHA = 0.30

# ==========================================================
# BEHAVIOUR ENGINE
# ==========================================================
EAR_DROP_THRESH = -0.10
MAR_SPIKE_THRESH = 0.30
YAW_THRESH = 25.0
PITCH_THRESH = 20.0
MICROSLEEP_FRAMES = 15
YAWN_FRAMES = 20
DISTRACTION_FRAMES = 60
PHONE_FRAMES = 10
HANDS_OFF_FRAMES = 15
LONG_BLINK_DURATION = 0.40
BEHAVIOUR_COOLDOWN_FRAMES = 90
BEHAVIOUR_MIN_QUALITY = 0.6

# ==========================================================
# HAND LANDMARKER
# ==========================================================
# A cabin realistically holds at most ~4 occupants x 2 hands. Capping this
# (was hardcoded to 20) cuts wasted compute and reduces low-quality/ghost
# hand detections in a cluttered scene.
MAX_HANDS = 8
HAND_DETECTION_CONFIDENCE = 0.50
HAND_PRESENCE_CONFIDENCE = 0.50
HAND_TRACKING_CONFIDENCE = 0.50
# Run the hand model every Nth frame (1 = every frame). Hands move fast, so
# this defaults to 1; raise it only if you need more headroom on weak hardware.
HAND_DETECT_EVERY_N_FRAMES = 1

# ==========================================================
# PHONE DETECTOR
# ==========================================================
PHONE_CONFIDENCE = 0.35
PHONE_ASSOCIATION_DISTANCE = 100
# YOLO is the single most expensive stage in the pipeline. Phone/no-phone
# state doesn't change frame-to-frame as fast as eyes or head pose, so we
# reuse the last result between detections instead of running every frame.
PHONE_DETECT_EVERY_N_FRAMES = 2

# ==========================================================
# HAND ASSOCIATION
# ==========================================================
HAND_FACE_DISTANCE_RATIO = 1.50
PHONE_HAND_DISTANCE_RATIO = 1.20

# ==========================================================
# DASHBOARD
# ==========================================================
DEBUG_MODE = True
SHOW_TRACK_IDS = True
SHOW_LANDMARKS = True
SHOW_HEAD_POSE = True
SHOW_HANDS = True
SHOW_PHONES = True
PANEL_TRANSPARENCY = 0.65
LEFT_PANEL_WIDTH = 300
RIGHT_PANEL_WIDTH = 300
THEME = "DARK"

# ==========================================================
# LOGGING
# ==========================================================
SAVE_CSV = True
SAVE_VIDEO = False
SAVE_SCREENSHOTS = False

# ==========================================================
# DRAWING
# ==========================================================
FONT = cv2.FONT_HERSHEY_SIMPLEX
STATUS_FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_SCALE = 0.60
STATUS_SCALE = 0.80
THICKNESS = 2

CALIBRATION_MIN_QUALITY = 0.6
CALIBRATION_MAX_YAW = 20.0
CALIBRATION_MAX_PITCH = 15.0
CALIBRATION_MIN_EAR = 0.15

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

STATUS_COLORS = {
    "NORMAL": GREEN,
    "NOTICE": CYAN,
    "YAWNING": YELLOW,
    "DROWSINESS": RED,
    "LOOKING AWAY": ORANGE,
    "NO_DRIVER": MAGENTA,
    "PHONE USAGE": BLUE
}