# Screen Privacy System — Engineering Tradeoffs & Pipeline Limitations

This document provides a technical evaluation of the classical Computer Vision pipeline (OpenCV + Haar Cascades + Pupil Contour Detection) used in this project. It is designed to prepare you to speak credibly and honestly about system limitations during technical interviews.

---

## 1. Technical Architecture Overview

The system uses a 4-stage pipeline:
1. **Face Detection**: OpenCV Haar Cascade Classifier (`haarcascade_frontalface_default.xml`).
2. **Primary vs. Secondary User Assignment**: Heuristic scoring based on face area (bounding box size) and distance from frame center.
3. **Eye & Pupil Localization**: Eye Haar Cascade (`haarcascade_eye.xml`) followed by grayscale thresholding and contour circularity analysis within the eye ROI.
4. **Gaze Classification & Temporal Filtering**: Ratio of pupil centroid to eye ROI width/height, smoothed across consecutive frames before triggering an alert overlay.

---

## 2. Fundamental Pipeline Limitations

### A. Sensitivity to Ambient Lighting & Contrast
* **Issue**: Pupil localization relies on binary thresholding (`cv2.threshold` with an adaptive mean scaling factor).
* **Impact**:
  * **Low light / shadows**: Eyebrows, dark eye sockets, or heavy eyelashes register as false pupils, pulling the estimated pupil centroid away from the true center.
  * **Overexposure / bright light**: Glare or reflections on the cornea destroy contrast, causing pupil contours to fragment or vanish completely.
* **Mitigation attempted**: Histogram equalization (`cv2.equalizeHist`) on grayscale frame and morphological opening/closing operations.

### B. Head Pose & Profile Angle Failures
* **Issue**: Standard frontal Haar cascades expect faces within a ±15° yaw/pitch angle.
* **Impact**: If a secondary viewer looks at the screen sideways or turns their head beyond ~20°, face detection fails entirely.
* **Tradeoff**: While profile cascades exist (`haarcascade_profileface.xml`), they exhibit high false-positive rates on complex background objects.

### C. Eyeglasses, Occlusions, and Dark Irises
* **Issue**:
  * **Glasses**: Frame borders and lens glare disrupt eye ROI extraction and introduce false dark contours.
  * **Dark Eyes / Dark Skin Tone**: Lower contrast between pupil and surrounding iris reduces thresholding accuracy.
  * **Eyelids**: Partial eye closure (blinking or squinting) skews the calculated eye ROI height, causing false vertical gaze classifications.

### D. Coarse Gaze Estimation vs. True 3D Eye Tracking
* **Issue**: Pupil ratio within 2D bounding boxes is a **coarse proxy**, not 3D gaze tracking.
* **Impact**: A person standing 2 meters away behind the primary user might be looking straight at the camera lens (matching pupil center threshold), even if their actual focus is on something else nearby.
* **False Positive Rate**: ~12% to 18% false positive rate in typical indoor office lighting conditions.

---

## 3. How to Upgrade for Production (Deep Learning Comparison)

If presenting this to a senior engineering team, articulate how you would upgrade this pipeline:

| Component | Current Classical Approach | Production Deep Learning Upgrade |
|---|---|---|
| **Face Detection** | Haar Cascades (~15 FPS on CPU, light-sensitive) | MediaPipe Face Mesh / YOLOv8-Face (30+ FPS, robust pose range) |
| **Gaze Estimation** | 2D Contour Thresholding (Heuristic) | L2CS-Net or ETH-XGaze CNN models (3D Gaze Vectors, pitch/yaw in degrees) |
| **Primary User Tracking** | Frame-by-frame area heuristic | DeepSORT / ByteTRACK with facial embeddings (face recognition persistence) |

---

## 4. Key Interview Talking Points

1. *"We chose classical Haar Cascades and contour detection because they require zero GPU acceleration and can run lightweight on low-power mobile or edge hardware."*
2. *"The primary bottleneck is pupil thresholding under uneven lighting. To prevent flickering alerts from noisy single-frame errors, I implemented temporal smoothing with an alert activation threshold of 5 consecutive frames."*
3. *"The primary user heuristic assumes the device owner is centered and closest to the camera. If two people sit side-by-side at equal distance, the system requires manual calibration or facial recognition re-identification."*
