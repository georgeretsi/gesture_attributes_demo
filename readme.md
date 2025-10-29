# Gesture Recognition – Inference Code

<a href="https://ieeexplore.ieee.org/document/9831118">
  <img src="assets/gesture_recognition.jpg" height="180px" alt="Gesture Recognition Example">
</a>

This repository contains the **inference code** for the following paper:

> **Retsinas, G., Filntisis, P. P., Kardaris, N., & Maragos, P. (2022, June). Attribute-based Gesture Recognition: Generalization to Unseen Classes.**  
> *In 2022 IEEE 14th Image, Video, and Multidimensional Signal Processing Workshop (IVMSP) (pp. 1–5). IEEE.*  
> [DOI: 10.1109/IVMSP54334.2022.9831118](https://ieeexplore.ieee.org/document/9831118)

The repository provides:
- A **pip-installable core package** (`gesture_recognition_core/`)
- A **standalone demo** (`demo/`)

---

## Contents

1. [Core Package (Pip Installable)](#core-package-pip-installable)  
2. [Demo Application](#demo-application)  
3. [Detailed Description](#detailed-description)

---

### Core Package (Pip Installable)

The `gesture_recognition_core/` directory contains a lightweight Python package for gesture recognition based on MediaPipe hand keypoints and a PyTorch classifier.

**Installation**

```bash
cd gesture_recognition_core/
pip install .
```

**Usage Example**

```python
from gesture_recognition_core.gesture_recognizer import GestureRecognizer

recognizer = GestureRecognizer() # Initialize the gesture recognizer
```

### Demo Application

The `demo/` directory provides a **standalone script** (`demo.py`) that demonstrates how to run gesture recognition outside of any robotics or ROS environment. It processes a webcam or video stream, detects gestures, and visualizes the results in real time.

**Prerequisites**  
- Python 3.x  
- OpenCV (`pip install opencv-python`)  
- PyTorch (CPU or GPU version)

**Run the Demo**

```bash
cd demo
python demo.py
```

By default, the demo opens the file in demo/samples/gesture_input_demo.mp4.

---

### Detailed Description

**Lightweight and Real-Time**  
This gesture recognition method runs at approximately **20 fps** on an Intel i7 CPU and has a model size of only **3.5 MB**, making it suitable for real-time applications with limited compute resources.

**Workflow**  
- **MediaPipe** detects or tracks hand keypoints (21 per hand).  
- A **sliding window** of consecutive frames (e.g., 16) is used to form a sequence.  
- A small **PyTorch model (`Skeleton2Action`)** classifies the gesture based on temporal dynamics.  
- The recognized gesture is displayed or output along with confidence scores.

**Recognized Gestures**  

<div align="center">

|                      |                        |
|------------------------------|--------------------------------|
| Closed Fist                  | L Sign                         |
| Hang Loose                   | Middle Finger                  |
| OK Sign                      | Open Hand                      |
| Peace Sign                   | Pointing Forefinger            |
| Pointing Two Fingers         | Thumb Up                       |
| Thumb Down                   | Reaching HMI Forefinger        |
| Reaching HMI Two Fingers     | Reaching HMI Hand              |
| Rotation Forefinger CW       | Rotation Forefinger CCW        |
| Rotation Two Fingers CW      | Rotation Two Fingers CCW       |
| Single Click Forefinger      | Single Click Two Fingers       |
| Thumb Left                   | Thumb Right                    |

</div>

**Performance**  
- Tested on the [NVGesture](https://research.nvidia.com/publication/2016-06_online-detection-and-classification-dynamic-hand-gestures-recurrent-3d) dataset: **79.25% accuracy**  
- Tested on the [DHGR](https://ieee-dataport.org/documents/dataset-dynamic-hand-gesture-recognition-systems) dataset: **97.03% accuracy**

**Acknowledgements**  
We acknowledge:
- [MediaPipe](https://mediapipe.readthedocs.io/en/latest/solutions/hands.html) for hand keypoint extraction.  
- [PyTorch](https://pytorch.org/) for model training and inference.  
