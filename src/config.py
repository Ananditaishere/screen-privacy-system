"""
Configuration module for the Screen Privacy System.

Contains all tunable parameters, thresholds, and file paths
used across the detection pipeline. Adjust these values to
calibrate sensitivity for different environments.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
# Haar cascade XML files — shipped with OpenCV, copied locally for portability
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASCADE_DIR = os.path.join(BASE_DIR, "cascades")

FACE_CASCADE_PATH = os.path.join(CASCADE_DIR, "haarcascade_frontalface_default.xml")
EYE_CASCADE_PATH = os.path.join(CASCADE_DIR, "haarcascade_eye.xml")

# ─── Face Detection ──────────────────────────────────────────────────────────
# scaleFactor: how much the image size is reduced at each scale (1.1 = 10%)
# minNeighbors: how many neighbors each rectangle should have to be retained
# minSize: minimum face size in pixels (filters out tiny false-positive detections)
FACE_SCALE_FACTOR = 1.2
FACE_MIN_NEIGHBORS = 5
FACE_MIN_SIZE = (60, 60)

# ─── Eye Detection ───────────────────────────────────────────────────────────
EYE_SCALE_FACTOR = 1.1
EYE_MIN_NEIGHBORS = 5
EYE_MIN_SIZE = (20, 20)

# ─── Primary User Identification ─────────────────────────────────────────────
# The primary user is identified as the largest face that is also close to the
# center of the frame. This weight controls how much "closeness to center"
# matters vs. pure face size.
#   score = face_area * (1.0 - CENTER_WEIGHT * normalized_distance_from_center)
PRIMARY_USER_CENTER_WEIGHT = 0.3

# ─── Gaze Estimation ─────────────────────────────────────────────────────────
# After detecting the pupil within the eye ROI, we compute a horizontal ratio:
#   gaze_ratio = pupil_center_x / eye_roi_width
# A ratio near 0.5 means looking straight ahead (at the screen).
# Values < GAZE_LEFT_THRESHOLD suggest looking left.
# Values > GAZE_RIGHT_THRESHOLD suggest looking right.
# If the ratio is between these thresholds, the person is considered to be
# "looking at the screen."
GAZE_LEFT_THRESHOLD = 0.35
GAZE_RIGHT_THRESHOLD = 0.65

# Vertical gaze threshold (similar logic)
GAZE_UP_THRESHOLD = 0.35
GAZE_DOWN_THRESHOLD = 0.65

# ─── Privacy Alert ───────────────────────────────────────────────────────────
# How many consecutive frames a secondary viewer must be gazing at the screen
# before the alert triggers. This reduces false positives from momentary glances.
ALERT_FRAME_THRESHOLD = 5

# Alert banner height (pixels from top of frame)
ALERT_BANNER_HEIGHT = 60

# Blur strength when privacy alert is active (odd number for Gaussian kernel)
ALERT_BLUR_STRENGTH = 51

# ─── Webcam ──────────────────────────────────────────────────────────────────
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
