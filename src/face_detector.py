"""
Face Detection Module

Uses OpenCV's Haar Cascade classifiers to detect faces in video frames.
Identifies the primary user (largest, most centered face) and any
secondary viewers present in the frame.
"""

import cv2
import numpy as np
from . import config


class FaceDetector:
    """
    Detects faces using Haar Cascade classifiers.
    
    Attributes:
        face_cascade: cv2.CascadeClassifier for frontal face detection
        eye_cascade:  cv2.CascadeClassifier for eye detection within face ROIs
    """

    def __init__(self):
        """Load the Haar Cascade models from the cascades directory."""
        self.face_cascade = cv2.CascadeClassifier(config.FACE_CASCADE_PATH)
        self.eye_cascade = cv2.CascadeClassifier(config.EYE_CASCADE_PATH)

        # Verify cascades loaded correctly
        if self.face_cascade.empty():
            raise FileNotFoundError(
                f"Face cascade not found at: {config.FACE_CASCADE_PATH}\n"
                "Run: python -m src.setup_cascades to copy them."
            )
        if self.eye_cascade.empty():
            raise FileNotFoundError(
                f"Eye cascade not found at: {config.EYE_CASCADE_PATH}\n"
                "Run: python -m src.setup_cascades to copy them."
            )

    def detect_faces(self, frame):
        """
        Detect all faces in a video frame.

        Args:
            frame: BGR image (numpy array) from the webcam

        Returns:
            List of face rectangles as (x, y, w, h) tuples.
            Each rectangle defines the bounding box of a detected face.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Histogram equalization improves detection under uneven lighting
        gray = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=config.FACE_SCALE_FACTOR,
            minNeighbors=config.FACE_MIN_NEIGHBORS,
            minSize=config.FACE_MIN_SIZE,
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        # detectMultiScale returns a numpy array or empty tuple
        if len(faces) == 0:
            return []

        return [tuple(f) for f in faces]

    def detect_eyes(self, face_roi_gray):
        """
        Detect eyes within a grayscale face region of interest.

        Args:
            face_roi_gray: Grayscale cropped image of a face region

        Returns:
            List of eye rectangles as (x, y, w, h) tuples,
            relative to the face ROI (not the full frame).
        """
        eyes = self.eye_cascade.detectMultiScale(
            face_roi_gray,
            scaleFactor=config.EYE_SCALE_FACTOR,
            minNeighbors=config.EYE_MIN_NEIGHBORS,
            minSize=config.EYE_MIN_SIZE
        )

        if len(eyes) == 0:
            return []

        # Filter: eyes should be in the upper half of the face
        face_h = face_roi_gray.shape[0]
        valid_eyes = []
        for (ex, ey, ew, eh) in eyes:
            # Eye center should be in the upper 60% of the face
            eye_center_y = ey + eh // 2
            if eye_center_y < face_h * 0.6:
                valid_eyes.append((ex, ey, ew, eh))

        # Sort by x-coordinate (left eye first)
        valid_eyes.sort(key=lambda e: e[0])

        # Take at most 2 eyes
        return valid_eyes[:2]

    def identify_primary_user(self, faces, frame_shape):
        """
        Identify which face belongs to the primary user (the person
        sitting in front of the screen).

        Heuristic: the primary user's face is typically the largest
        and closest to the center of the frame.

        Args:
            faces: List of (x, y, w, h) face rectangles
            frame_shape: (height, width, channels) of the frame

        Returns:
            Index of the primary user in the faces list,
            or -1 if no faces are detected.
        """
        if not faces:
            return -1

        frame_h, frame_w = frame_shape[:2]
        center_x, center_y = frame_w / 2, frame_h / 2

        best_score = -1
        best_idx = 0

        for i, (x, y, w, h) in enumerate(faces):
            # Face area (larger = more likely the primary user)
            area = w * h

            # Distance from face center to frame center (normalized)
            face_cx = x + w / 2
            face_cy = y + h / 2
            max_dist = np.sqrt(center_x ** 2 + center_y ** 2)
            dist = np.sqrt((face_cx - center_x) ** 2 + (face_cy - center_y) ** 2)
            normalized_dist = dist / max_dist

            # Combined score: area weighted by proximity to center
            score = area * (1.0 - config.PRIMARY_USER_CENTER_WEIGHT * normalized_dist)

            if score > best_score:
                best_score = score
                best_idx = i

        return best_idx
