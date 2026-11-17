# Project AEGIS - Real-time Biometric Threat Detection (v2.2)

Project AEGIS is an advanced multi-layered security and biometric threat detection system designed for real-time monitoring, multi-sensor threat fusion, and automatic emergency escalation.

It integrates visual, acoustic, kinetic, and emotional telemetry into a unified **Threat Fusion Scoring Engine** to calculate the real-time risk level of tracked targets and automatically trigger emergency alerts (SMS and automated phone calls) via Twilio.

---

## Architecture Overview

1. **Acoustic Monitoring (Layer 0 & 0.2):**
   * RMS noise-spike detection.
   * YAMNet audio classifier for gunshots, screams, explosions, and sirens.
2. **SOS Keyword Spotting (Layer 0.5):**
   * Continuous keyword listener (Whisper / SpeechRecognition fallback) detecting distress terms ("help", "sos", "danger", "police", etc.).
3. **Weapon Detection (Layer 1):**
   * Fine-tuned YOLOv8 model (`weapon_yolov8n.pt`) tracking guns, knives, scissors, and baseball bats alongside person tracking via BoT-SORT.
4. **Emotion & Kinetic Analysis (Layer 2):**
   * Emotion classification (DeepFace / MediaPipe face geometry).
   * Kinematic assault detection (MediaPipe Pose & Hands tracking wrist velocity, closed fists, and hip drops).
5. **Video Action Recognition (Layer 2.5):**
   * MoViNet action classifier for combat movements (punches, strikes, kicks).
6. **Threat Fusion & Escalation (Layer 8):**
   * Weighted scoring matrix triggering automated Twilio calls and SMS dispatches when critical threat thresholds (>80) are breached.
7. **Telemetry Dashboard (`dashboard.py`):**
   * Standalone PySide6 desktop dashboard running out-of-process to display live FPS, RMS audio levels, and active threat targets.

---

## Getting Started

### 1. Prerequisites
* Python 3.10+
* Webcam & Microphone
* Twilio account (for SMS / Call alerts)
* Roboflow account (optional, for dataset sync)

### 2. Installation

Clone the repository:
```bash
git clone https://github.com/jeswin2244/AEIGS.git
cd AEIGS
```

Install required dependencies:
```bash
pip install -r requirements.txt
```

### 3. Environment Configuration

Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

Edit `.env` with your credentials:
```ini
# Twilio Emergency Alerts
TWILIO_SID=your_twilio_account_sid_here
TWILIO_AUTH=your_twilio_auth_token_here
TWILIO_FROM=+1XXXXXXXXXX
DESTINATION_PHONE=+1XXXXXXXXXX

# Roboflow Integration (Optional)
ROBOFLOW_API_KEY=your_roboflow_api_key_here
ROBOFLOW_WORKSPACE=your_workspace_name
ROBOFLOW_PROJECT=aegis-weapon-detector
```

> **Security Note:** The `.env` file is excluded in `.gitignore` to prevent secret leakage. Never commit your `.env` file to version control.

---

## Running the Application

### Launch Main Detection Engine:
```bash
python aeigs.py
```
Optional CLI flags:
* `--phone` / `-p`: Override destination alert phone number (e.g. `python aeigs.py --phone +1234567890`)

### Launch Telemetry Dashboard (in a separate terminal):
```bash
python dashboard.py
```

---

## Dataset & Model Training Tools

* `build_dataset.py`: Assembles multi-class weapon images and annotations into YOLO format.
* `update_knife_dataset.py`: Filters and curates unique knife training data with MD5 de-duplication.
* `train_model.py`: Trains YOLOv8 on `aegis_weapons_dataset` to produce fine-tuned `weapon_yolov8n.pt`.
* `upload_to_roboflow.py` / `upload_knives_to_roboflow.py`: Uploads labeled datasets to Roboflow Universe.
