"""
Configuration file that contains all parameters for 
detection, tracking, and validation
"""

import numpy as np

# ============================================================================
# VIDEO AND DATA PATHS
# ============================================================================
VIDEO_URL = "https://www.youtube.com/watch?v=mkquDCpPD9c"
DEFAULT_VIDEO_PATH = "data/downloaded_video.mp4"

# ============================================================================
# REGION OF INTEREST (ROI) CONFIGURATION
# ============================================================================
# ROI polygon coordinates (rectangle around chimney)
ROI_POLYGON = np.array([
    [250, 250],  # top-left 280 280
    [450, 250],  # top-right 400 280
    [450, 350],  # bottom-right 400 360
    [250, 350],  # bottom-left 280 360
], dtype=int)
# ROI_POLYGON = np.array([
#     [580, 550],  # top-left 280 280
#     [780, 550],  # top-right 400 280
#     [780, 720],  # bottom-right 400 360
#     [580, 720],  # bottom-left 280 360
# ], dtype=int)

# ============================================================================
# TEST SEGMENTS
# ============================================================================
TEST_SEGMENTS = [
    {"start": "0:05", "end": "0:16", "expected_count": 47, "name": "segment_1_baseline"},
    {"start": "0:33", "end": "0:54", "expected_count": 71, "name": "segment_2_medium"},
    {"start": "0:54", "end": "1:14", "expected_count": 151, "name": "segment_3_high_traffic"},
    {"start": "1:40", "end": "1:50", "expected_count": 54, "name": "segment_4_short_burst"},
    {"start": "9:52", "end": "10:10", "expected_count": 145, "name": "segment_5_extreme_density"}
]

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================
# YOLO Detection Parameters
YOLO_MODEL_PATH = "checkpoints/yolo11x.pt"
YOLO_DOWNLOAD_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt"
YOLO_CONFIDENCE = 0.08
YOLO_IOU = 0.4
YOLO_MAX_DET = 100
YOLO_MIN_BIRD_CONFIDENCE = 0.05

# SAM Segmentation Parameters
SAM_MODEL_PATH = "checkpoints/sam2_b.pt" # Model will be downloaded through ultralytics

# ============================================================================
# TRACKING CONFIGURATION
# ============================================================================
# Track Recovery System
TRACK_RECOVERY_ENABLED = True
MAX_FRAMES_TO_RECOVER = 5
RECOVERY_DISTANCE_THRESHOLD = 120
RECOVERY_CONFIDENCE_THRESHOLD = 0.6

# Basic Tracking Parameters
MAX_DISTANCE_FOR_MATCHING = 80
MIN_TRACK_LENGTH = 3
ROI_ENTRY_THRESHOLD = 0.1
TRACKING_ZONE_RADIUS = 150

# ============================================================================
# VALIDATION SYSTEM CONFIGURATION
# ============================================================================
VALIDATION_ENABLED = False  # Enable/disable post-entry validation
VALIDATION_DELAY_FRAMES = 8  # frames to wait before validating

FRAMES_TO_DISAPPEAR_THRESHOLD = 4  # bird must disappear within 2 frames
MOVEMENT_AWAY_THRESHOLD = 20  # pixels moved away from chimney
FAR_FROM_CHIMNEY_THRESHOLD = 100  # pixels far from chimney center
HORIZONTAL_MOVEMENT_RATIO = 2.5  # horizontal vs vertical movement
SIGNIFICANT_HORIZONTAL_MOVEMENT = 25  # pixels of horizontal movement
CLOSE_TO_ROI_THRESHOLD = 80  # pixels considered close to ROI
MIN_CLOSE_POSITIONS = 2  # minimum frames near ROI
REASONABLE_TRACK_MIN_LENGTH = 4  # minimum reasonable track length
REASONABLE_TRACK_MAX_LENGTH = 15  # maximum before considering fly-past
AVG_DISTANCE_THRESHOLD = 90  # average distance to ROI center

# ============================================================================
# VISUALIZATION CONFIGURATION
# ============================================================================

# Colors for visualization (BGR format)
COLOR_ROI = (0, 255, 255)  # Yellow for ROI
COLOR_CONFIRMED = (0, 255, 0)  # Green for confirmed entries
COLOR_PENDING = (0, 255, 255)  # Yellow for pending validation
COLOR_REJECTED = (0, 0, 255)  # Red for rejected

# Text overlay settings
OVERLAY_OPACITY = 0.2
TEXT_SCALE_LARGE = 1.0
TEXT_SCALE_MEDIUM = 0.6
TEXT_SCALE_SMALL = 0.4
TEXT_THICKNESS_LARGE = 2
TEXT_THICKNESS_MEDIUM = 1

# ============================================================================
# OUTPUT CONFIGURATION
# ============================================================================
OUTPUT_VIDEO_FPS = None  # Use source video FPS if None
OUTPUT_VIDEO_CODEC = "mp4v"
OUTPUT_JSON_INDENT = 4

DEBUG_MODE = False