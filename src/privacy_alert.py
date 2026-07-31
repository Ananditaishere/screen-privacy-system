"""
Privacy Alert Module

Renders visual alerts on the video frame when a secondary viewer
is detected looking at the screen. Supports two alert modes:
1. Banner — a red warning banner at the top of the frame
2. Blur — the entire frame is blurred to obscure screen content

Includes a temporal filter (frame counter) to avoid false alarms
from momentary detections.
"""

import cv2
import numpy as np
from . import config


class PrivacyAlert:
    """
    Manages the privacy alert state and rendering.
    
    Uses a frame counter to implement temporal smoothing:
    the alert only activates after the threat persists for
    ALERT_FRAME_THRESHOLD consecutive frames, and deactivates
    immediately when the threat disappears.
    """

    def __init__(self):
        """Initialize the alert state."""
        self.threat_counter = 0    # Consecutive frames with a gazing secondary viewer
        self.alert_active = False  # Whether the alert is currently displayed

    def update(self, secondary_gazing):
        """
        Update the alert state based on the current frame's detection.

        Args:
            secondary_gazing: bool — True if a secondary viewer is
                              currently gazing at the screen

        Returns:
            bool — whether the alert should be active this frame
        """
        if secondary_gazing:
            self.threat_counter += 1
            if self.threat_counter >= config.ALERT_FRAME_THRESHOLD:
                self.alert_active = True
        else:
            self.threat_counter = 0
            self.alert_active = False

        return self.alert_active

    def render(self, frame):
        """
        Render the privacy alert overlay on the frame.

        Applies:
        1. A Gaussian blur to the entire frame (obscures content)
        2. A red warning banner at the top with alert text

        Args:
            frame: BGR image (numpy array) — modified in-place

        Returns:
            The modified frame with alert overlay applied
        """
        if not self.alert_active:
            return frame

        h, w = frame.shape[:2]

        # ── Step 1: Blur the entire frame ──
        blurred = cv2.GaussianBlur(
            frame,
            (config.ALERT_BLUR_STRENGTH, config.ALERT_BLUR_STRENGTH),
            0
        )
        # Blend: mostly blurred with a slight hint of original
        frame = cv2.addWeighted(blurred, 0.85, frame, 0.15, 0)

        # ── Step 2: Red warning banner ──
        banner_h = config.ALERT_BANNER_HEIGHT
        # Semi-transparent red overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (0, 0, 200), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        # Warning text
        text = "PRIVACY ALERT: Someone is looking at your screen!"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (banner_h + text_size[1]) // 2
        cv2.putText(frame, text, (text_x, text_y), font, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

        # Pulsing border effect (alternates intensity based on frame count)
        border_color = (0, 0, 255)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border_color, 4)

        return frame

    def draw_debug_info(self, frame, faces, primary_idx, secondary_gaze_results):
        """
        Draw debug annotations on the frame (face boxes, gaze info).
        Useful for development and demonstration.

        Args:
            frame: BGR image to annotate
            faces: List of (x, y, w, h) face rectangles
            primary_idx: Index of the primary user in faces list
            secondary_gaze_results: List of gaze result dicts for each
                                     secondary face

        Returns:
            Annotated frame
        """
        for i, (x, y, w, h) in enumerate(faces):
            if i == primary_idx:
                # Primary user — green box
                color = (0, 200, 0)
                label = "You"
            else:
                # Secondary viewer
                sec_idx = i if i < primary_idx else i - 1
                if sec_idx < len(secondary_gaze_results):
                    gaze = secondary_gaze_results[sec_idx]
                    if gaze.get("looking_at_screen", False):
                        color = (0, 0, 255)  # Red — looking at screen
                        conf = gaze.get("confidence", 0)
                        label = f"LOOKING ({conf:.0%})"
                    else:
                        color = (255, 165, 0)  # Orange — present but not looking
                        label = "Not looking"
                else:
                    color = (200, 200, 200)
                    label = "Unknown"

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(frame, (x, y - 22), (x + label_size[0] + 8, y), color, -1)
            cv2.putText(frame, label, (x + 4, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        return frame
