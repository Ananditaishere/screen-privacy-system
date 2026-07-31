"""
Main Entry Point for AI-Based Mobile Screen Privacy System

Runs a live camera feed (or image/video file), processes every frame to detect:
1. Primary user vs. secondary viewers
2. Gaze orientation of secondary viewers
3. Displays on-screen privacy alert (blur & warning banner) when active gaze is detected.

Press 'q' or ESC to quit.
Press 'd' to toggle debug mode annotations.
"""

import cv2
import time
import argparse
import sys
import os

# Ensure parent directory is in path for module imports when run directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.face_detector import FaceDetector
from src.gaze_estimator import GazeEstimator
from src.privacy_alert import PrivacyAlert
from src import config


def run_pipeline(source=0, debug=True):
    """
    Main loop reading from video source (webcam index or file path).

    Args:
        source: Camera index (int) or video file path (str)
        debug: bool — whether to draw bounding boxes and status labels
    """
    print("=" * 60)
    print("  AI-Based Mobile Screen Privacy System")
    print("=" * 60)
    print("Initializing components...")

    try:
        detector = FaceDetector()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    gaze_estimator = GazeEstimator()
    alert_system = PrivacyAlert()

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Could not open video source '{source}'.")
        print("Note: If running in a headless environment or without a webcam, test mode can be used.")
        return

    print("Pipeline started successfully.")
    print("Controls:")
    print("  [Q] or [ESC] : Quit application")
    print("  [D]          : Toggle debug overlay")
    print("-" * 60)

    fps = 0
    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video stream or cannot read frame.")
            break

        frame_count += 1

        # Resize for consistent processing speed if frame is large
        h, w = frame.shape[:2]
        if w > 640:
            scale = 640 / w
            frame = cv2.resize(frame, (640, int(h * scale)))

        # 1. Detect faces
        faces = detector.detect_faces(frame)

        secondary_gaze_results = []
        secondary_gazing = False

        if faces:
            # 2. Identify primary user
            primary_idx = detector.identify_primary_user(faces, frame.shape)

            # 3. Analyze gaze for all secondary faces
            for i, face_rect in enumerate(faces):
                if i == primary_idx:
                    continue  # Skip primary user

                # Detect eyes in secondary face ROI
                fx, fy, fw, fh = face_rect
                face_roi_gray = cv2.cvtColor(frame[fy:fy+fh, fx:fx+fw], cv2.COLOR_BGR2GRAY)
                eye_rects = detector.detect_eyes(face_roi_gray)

                # Estimate gaze
                gaze_res = gaze_estimator.analyze_face_gaze(frame, face_rect, eye_rects)
                secondary_gaze_results.append(gaze_res)

                if gaze_res.get("looking_at_screen", False):
                    secondary_gazing = True
        else:
            primary_idx = -1

        # 4. Update privacy alert state
        is_alert_active = alert_system.update(secondary_gazing)

        # 5. Render debug info if enabled
        if debug:
            frame = alert_system.draw_debug_info(frame, faces, primary_idx, secondary_gaze_results)

        # 6. Render alert overlay (blur & banner) if triggered
        frame = alert_system.render(frame)

        # Compute FPS
        elapsed = time.time() - start_time
        if elapsed > 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            start_time = time.time()

        # Draw FPS indicator
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Show output window
        cv2.imshow("Screen Privacy System", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 'q' or ESC
            break
        elif key == ord('d'):
            debug = not debug
            print(f"Debug overlay: {'ON' if debug else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    print("Privacy system stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI-Based Mobile Screen Privacy System")
    parser.add_argument("--source", default=0, help="Camera index or video file path (default: 0)")
    parser.add_argument("--no-debug", action="store_true", help="Disable debug bounding boxes")

    args = parser.parse_args()

    # Convert numeric camera index if possible
    source = args.source
    if str(source).isdigit():
        source = int(source)

    run_pipeline(source=source, debug=not args.no_debug)
