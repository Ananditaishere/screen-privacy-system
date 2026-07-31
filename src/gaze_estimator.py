"""
Gaze Estimation Module

Estimates whether a detected face is looking at the screen by analyzing
pupil position within the eye region. Uses contour detection on a
thresholded eye ROI to locate the pupil center, then computes a
gaze ratio indicating horizontal and vertical gaze direction.

Limitations (documented honestly for interview discussion):
- Works best with frontal faces and good, even lighting
- Glasses/sunglasses severely degrade accuracy
- Profile views (>30° off-axis) are not supported
- Dark irises on dark skin may require threshold adjustment
- The method gives a coarse "looking at screen" vs "looking away"
  classification, not precise gaze point tracking
"""

import cv2
import numpy as np
from . import config


class GazeEstimator:
    """
    Estimates gaze direction from eye region images.
    
    The core algorithm:
    1. Convert eye ROI to grayscale
    2. Apply Gaussian blur to reduce noise
    3. Binary threshold to isolate the dark pupil
    4. Find contours in the thresholded image
    5. Identify the pupil as the largest circular contour
    6. Compute the pupil's position ratio within the eye ROI
    7. Classify gaze as "screen" (center) or "away" (left/right/up/down)
    """

    def estimate_gaze(self, eye_roi):
        """
        Estimate gaze direction from a color eye ROI.

        Args:
            eye_roi: BGR image (numpy array) of the eye region,
                     cropped from the face ROI

        Returns:
            dict with:
                - 'looking_at_screen': bool — True if gaze is directed at screen
                - 'h_ratio': float — horizontal pupil position (0=left, 1=right)
                - 'v_ratio': float — vertical pupil position (0=top, 1=bottom)
                - 'pupil_detected': bool — whether a pupil contour was found
        """
        result = {
            "looking_at_screen": False,
            "h_ratio": 0.5,
            "v_ratio": 0.5,
            "pupil_detected": False
        }

        if eye_roi is None or eye_roi.size == 0:
            return result

        # Convert to grayscale
        gray = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2GRAY)

        # Blur to reduce noise (especially from eyelashes, reflections)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)

        # Binary threshold — pupil is the darkest region in the eye
        # We use an adaptive approach: threshold at 30% of the mean intensity
        mean_val = np.mean(gray)
        threshold_val = max(30, int(mean_val * 0.3))
        _, thresh = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY_INV)

        # Morphological operations to clean up the binary image
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

        # Find contours (pupil candidates)
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return result

        # Select the best pupil candidate:
        # - Must be roughly circular (aspect ratio near 1:1)
        # - Should be the largest qualifying contour
        best_contour = None
        best_area = 0

        eye_h, eye_w = gray.shape[:2]
        min_area = (eye_w * eye_h) * 0.01   # At least 1% of eye area
        max_area = (eye_w * eye_h) * 0.45   # At most 45% of eye area

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue

            # Check circularity via bounding rectangle aspect ratio
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            if radius < 2:
                continue

            # Circularity = 4π × area / perimeter²
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            circularity = (4 * np.pi * area) / (perimeter ** 2)
            if circularity < 0.3:  # Very loose threshold — pupils aren't perfect circles
                continue

            if area > best_area:
                best_area = area
                best_contour = contour

        if best_contour is None:
            return result

        # Compute pupil center using moments
        M = cv2.moments(best_contour)
        if M["m00"] == 0:
            return result

        pupil_cx = int(M["m10"] / M["m00"])
        pupil_cy = int(M["m01"] / M["m00"])

        # Compute gaze ratios (0.0 to 1.0)
        h_ratio = pupil_cx / eye_w if eye_w > 0 else 0.5
        v_ratio = pupil_cy / eye_h if eye_h > 0 else 0.5

        # Clamp ratios to [0, 1]
        h_ratio = max(0.0, min(1.0, h_ratio))
        v_ratio = max(0.0, min(1.0, v_ratio))

        # Classify: is the person looking at the screen?
        looking_h = config.GAZE_LEFT_THRESHOLD <= h_ratio <= config.GAZE_RIGHT_THRESHOLD
        looking_v = config.GAZE_UP_THRESHOLD <= v_ratio <= config.GAZE_DOWN_THRESHOLD
        looking_at_screen = looking_h and looking_v

        result["looking_at_screen"] = looking_at_screen
        result["h_ratio"] = h_ratio
        result["v_ratio"] = v_ratio
        result["pupil_detected"] = True

        return result

    def analyze_face_gaze(self, frame, face_rect, eye_rects):
        """
        Analyze gaze for a specific face, using its detected eye regions.

        Args:
            frame: Full BGR frame from the webcam
            face_rect: (x, y, w, h) bounding box of the face
            eye_rects: List of (ex, ey, ew, eh) eye bounding boxes,
                       relative to the face ROI

        Returns:
            dict with:
                - 'looking_at_screen': bool
                - 'confidence': float (0-1, based on how many eyes confirm gaze)
                - 'eye_results': list of per-eye gaze dicts
        """
        fx, fy, fw, fh = face_rect
        face_roi = frame[fy:fy+fh, fx:fx+fw]

        if len(eye_rects) == 0:
            # No eyes detected — can't estimate gaze
            return {
                "looking_at_screen": False,
                "confidence": 0.0,
                "eye_results": []
            }

        eye_results = []
        for (ex, ey, ew, eh) in eye_rects:
            # Extract eye ROI from the face ROI
            eye_roi = face_roi[ey:ey+eh, ex:ex+ew]
            gaze = self.estimate_gaze(eye_roi)
            eye_results.append(gaze)

        # Aggregate: if ANY detected eye is looking at screen, flag it
        # Confidence = proportion of detected pupils that confirm screen gaze
        pupils_detected = [r for r in eye_results if r["pupil_detected"]]
        if not pupils_detected:
            return {
                "looking_at_screen": False,
                "confidence": 0.0,
                "eye_results": eye_results
            }

        looking_count = sum(1 for r in pupils_detected if r["looking_at_screen"])
        confidence = looking_count / len(pupils_detected)

        return {
            "looking_at_screen": looking_count > 0,
            "confidence": confidence,
            "eye_results": eye_results
        }
