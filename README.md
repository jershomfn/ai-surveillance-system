# AI-Based Smart Surveillance System

## Overview

This project is a real-time surveillance system that uses computer vision and deep learning to detect critical events such as vehicle collisions, fire, and abnormal crowd behaviour. The goal is to provide automated monitoring and early alerts from video streams.

The system processes either live webcam input or recorded video and produces annotated output highlighting detected events.

---

## Features

* Vehicle detection and tracking using YOLOv8
* Collision detection based on overlap, motion, and direction change
* Fire detection using a custom-trained YOLO model
* Panic detection using optical flow and motion variance
* Real-time visual alerts and alarm triggering
* Annotated video output generation

---

## Technologies Used

* Python
* OpenCV
* PyTorch
* Ultralytics YOLOv8
* NumPy

---


## How It Works

1. Video input is captured from a webcam or file
2. Objects (vehicles and fire) are detected using YOLO models
3. Vehicles are tracked across frames
4. Optical flow is used to analyze motion patterns
5. The system detects:

   * Collisions using multiple signals (IoU, velocity, direction)
   * Fire using persistent detection across frames
   * Panic situations using abnormal motion patterns
6. Alerts are triggered and visualized on the output

---

## Setup and Installation

### Clone the repository

```
git clone https://github.com/jershomfn/ai-surveillance-system.git
cd ai-surveillance-system
```

### Install dependencies

```
pip install -r requirements.txt
```

### Model files



* yolov8s.pt
* yolov8_fire.pt

---

## Running the Project

### Webcam input

```
python smt.py
```

### Video file input

```
python smt.py video.mp4
```

---

## Output

* Real-time display with detected events
* Bounding boxes for vehicles and fire
* Alerts for collision, fire, and panic
* Output video saved as:

```
output_smartsurveillance.mp4
```

---

## Dataset

The fire detection model is trained using a dataset sourced from Roboflow, exported in YOLOv8 format. The dataset includes annotated fire images and is preprocessed for model training.

---

## Notes

* Model weight files are not included in this repository
* Performance depends on hardware (GPU recommended)
* The project is intended for demonstration and academic use

---

## Author

Jershom
Data Science Postgraduate
