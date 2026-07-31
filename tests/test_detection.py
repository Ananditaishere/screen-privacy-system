"""
Unit tests for the Screen Privacy System detection components.
"""

import pytest
import numpy as np
import cv2
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.face_detector import FaceDetector
from src.gaze_estimator import GazeEstimator
from src.privacy_alert import PrivacyAlert


def create_dummy_eye_image(pupil_offset_x=0.5, pupil_offset_y=0.5):
    """Generates a synthetic eye ROI (white ellipse with dark pupil circle)."""
    img = np.ones((60, 100, 3), dtype=np.uint8) * 220
    # Sclera (white eye area)
    cv2.ellipse(img, (50, 30), (40, 20), 0, 0, 360, (255, 255, 255), -1)
    
    # Pupil (dark center)
    px = int(100 * pupil_offset_x)
    py = int(60 * pupil_offset_y)
    cv2.circle(img, (px, py), 8, (20, 20, 20), -1)
    return img


def test_face_detector_initialization():
    detector = FaceDetector()
    assert detector.face_cascade is not None
    assert detector.eye_cascade is not None


def test_primary_user_identification():
    detector = FaceDetector()
    # Mock face rectangles: [ (x, y, w, h), ... ]
    # Small face on edge vs large face in center
    faces = [(10, 10, 50, 50), (200, 150, 120, 120)]
    primary_idx = detector.identify_primary_user(faces, (480, 640, 3))
    assert primary_idx == 1  # Larger, centered face should be primary user


def test_gaze_estimator_center_pupil():
    estimator = GazeEstimator()
    centered_eye = create_dummy_eye_image(0.5, 0.5)
    result = estimator.estimate_gaze(centered_eye)
    
    assert result["pupil_detected"] is True
    assert result["looking_at_screen"] is True
    assert 0.4 <= result["h_ratio"] <= 0.6


def test_gaze_estimator_off_center_pupil():
    estimator = GazeEstimator()
    off_center_eye = create_dummy_eye_image(0.15, 0.5)  # Far left
    result = estimator.estimate_gaze(off_center_eye)
    
    assert result["pupil_detected"] is True
    assert result["looking_at_screen"] is False


def test_privacy_alert_smoothing():
    alert = PrivacyAlert()
    
    # Needs multiple consecutive frame triggers before activating
    assert alert.update(secondary_gazing=True) is False  # 1st frame
    assert alert.update(secondary_gazing=True) is False  # 2nd frame
    assert alert.update(secondary_gazing=True) is False  # 3rd frame
    assert alert.update(secondary_gazing=True) is False  # 4th frame
    assert alert.update(secondary_gazing=True) is True   # 5th frame -> ACTIVE!

    # Instant deactivation on clear frame
    assert alert.update(secondary_gazing=False) is False
