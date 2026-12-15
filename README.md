# SPOTTER
### IoT-Based Vehicle Fluid Leak Detection System

**SPOTTER** is an IoT-based robotic inspection system designed to detect and monitor suspected vehicle fluid leaks in parking areas.

The project combines robotics, sensor-based detection, computer vision, and a web dashboard to capture, analyze, and review potential fluid leaks.

## Project Overview

SPOTTER uses a mobile robot equipped with sensors and a camera to inspect surfaces beneath parked vehicles. When a potential fluid anomaly is detected, the system captures images and sends them to a Python-based API for AI-powered analysis using a YOLO model.

The results are displayed on a web dashboard, allowing users to review captured images, predictions, confidence scores, and sensor readings.

## Key Features

- **Robotic Inspection:** Mobile robot for inspecting parking areas.
- **Sensor-Based Detection:** Uses three IR sensors to identify surface-reflectance changes.
- **Camera Integration:** ESP32 camera captures images of suspected fluid spots.
- **AI-Powered Analysis:** YOLO-based image detection and classification.
- **Web Dashboard:** Displays system status, observations, images, and analysis results.
- **Robot Control:** Start and stop inspection through the dashboard.
- **Observation History:** Stores captured images and their associated analysis records.
- **Uncertainty Handling:** Low-confidence predictions are flagged for manual review.

## System Architecture

The system consists of four main components:

1. **Mobile Robot:** Performs inspection and collects sensor readings.
2. **Camera Module:** Captures images of suspected fluid spots.
3. **AI Processing Service:** Processes uploaded images using the trained YOLO model.
4. **Web Dashboard:** Displays inspection results and system information.

## Technologies Used

- Python
- YOLO / Ultralytics
- ESP32
- Arduino
- HTML, CSS, JavaScript
- Computer Vision
- IoT Communication
- REST-style HTTP API

## Project Structure

```text
SPOTTER/
├── oilscan_api.py
├── best.pt
├── requirements.txt
├── camera_auto.py
├── camera_test.py
├── camera_to_ai.py
├── robot_camera_bridge.py
├── spotter_hero.jpg
├── images/
├── firmware/
├── observations.jsonl
├── README.md
├── README_AR.md
└── start_oilscan.bat
```

## Installation and Setup

### Requirements

- Python 3.11
- pip
- A compatible camera and robot setup
- Wi-Fi network for local communication

### 1. Clone the Repository

```bash
git clone https://github.com/Ruba146/SPOTTER.git
cd SPOTTER
```

### 2. Install Dependencies

```bash
py -m pip install -r requirements.txt
```

### 3. Run the API and Dashboard

```bash
py oilscan_api.py
```

### 4. Open the Dashboard

Navigate to:

```text
http://127.0.0.1:8000
```

Keep the computer and robot on the same Wi-Fi network for local robot communication.

## Data Storage

SPOTTER stores captured JPEG images in the `images/` directory and appends observation records to `observations.jsonl`.

Each observation may include:
- Captured image
- Predicted fluid class
- Model confidence
- Sensor readings
- Event ID
- Timestamp
- Estimated travel distance

## Current Project Status

SPOTTER is an academic prototype developed to demonstrate the integration of IoT robotics and AI-based vehicle fluid leak inspection.

The system supports image capture, AI inference, observation storage, and dashboard visualization.

Predictions with insufficient confidence are marked as uncertain to avoid presenting unverified classifications as confirmed results.

## Important Notes

- The YOLO model requires the `best.pt` weights file.
- Camera and robot communication currently relies on the local network.
- The prototype does not claim GPS-based location tracking.
- Model accuracy and detection performance require further controlled testing.
- Wi-Fi credentials and API keys must never be committed to the public repository.

## Project Purpose

The goal of SPOTTER is to explore an intelligent and automated approach to vehicle fluid leak monitoring, helping improve inspection efficiency and support early identification of potential maintenance issues.

---

**SPOTTER — Smart Inspection for Safer Parking Environments.**
