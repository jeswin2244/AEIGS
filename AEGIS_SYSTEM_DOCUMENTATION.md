# AEGIS_SYSTEM_DOCUMENTATION.md

## 2.1 System Overview
Project AEGIS is a real-time, multi-modal threat detection system designed to analyze visual, audio, and kinematic data streams to identify potential security threats. 

The system operates primarily through an asynchronous video and audio pipeline. The primary input sources are a local web camera (via OpenCV) and a microphone (via sounddevice and SpeechRecognition). Data is processed through multiple distinct stages:
- **Audio Pipeline:** Calculates RMS levels for audio spikes, classifies environmental audio events using YAMNet, and continuously transcribes speech using Whisper (or fallbacks) to detect SOS keywords.
- **Vision & Kinematics Pipeline:** Captures video frames, runs object detection and tracking using YOLOv8, detects specific weapons using a custom fine-tuned YOLOv8 model, and analyzes regions of interest for human poses, hands, and facial landmarks using MediaPipe. Sequence actions are evaluated by MoViNet.
- **Fusion Stage:** An integrated Threat Fusion Engine assigns a unified threat score per tracked identity (person) by applying predefined weights to the collected multimodal evidence (emotion, weapon, SOS, audio events, persistence, proximity, and kinetics).
- **Escalation Stage:** If a person's threat score exceeds the critical threshold (80) with a 2-second persistence, the system uses Twilio to trigger SMS messages and automated phone calls to a configured phone number. Re-identification prevents duplicate alerting.
- **Dashboard/State Flow:** The main processing loop continually dumps system state to a JSON file (`aegis_state.json`). An independent GUI dashboard process reads this file to visualize the system status without blocking the detection loop.

## 2.2 Architecture Diagram
```mermaid
flowchart TD
    %% Audio Pipeline
    Mic[Microphone] --> RMS[RMS Spike Detection]
    Mic --> YAMNet[YAMNet Audio Classifier]
    Mic --> SOS[Speech Recognition / Whisper]
    RMS --> ThreatEngine
    YAMNet --> ThreatEngine
    SOS --> ThreatEngine

    %% Visual Pipeline
    Cam[Camera] --> FrameAcq[Frame Acquisition]
    FrameAcq --> DetectTrack[YOLOv8 Detection & Tracking]
    FrameAcq --> WeaponDetect[Custom YOLOv8 Weapon Detection]
    FrameAcq --> FrameBuffer[Frame Ring Buffer]
    FrameBuffer --> MoViNet[MoViNet Action Recognition]
    
    DetectTrack --> RegionExtract[Target Region of Interest]
    RegionExtract --> Pose[MediaPipe Pose & Hands]
    RegionExtract --> Face[DeepFace / MediaPipe Face Mesh]
    RegionExtract --> ReID[InsightFace / Color Histogram]
    
    WeaponDetect -.->|Spatial Association| DetectTrack
    
    MoViNet --> ThreatEngine
    Pose --> ThreatEngine
    Face --> ThreatEngine
    
    %% Threat Fusion and Escalation
    ThreatEngine((Threat Fusion Engine)) --> ThreatState[Threat State Assessment]
    ThreatState -->|Score > 80| Persistence[2s Persistence Check]
    Persistence --> Cooldown[10s Alert Cooldown]
    Cooldown --> ReIDCheck[Re-ID Duplicate Check]
    ReIDCheck --> Twilio[Twilio SMS & Call Webhook]
    
    ThreatState --> StateFile[(aegis_state.json)]
    StateFile --> Dashboard[PySide6 Dashboard]
```

---

# 3. AI/ML Components

### YAMNet
*   **Status:** IMPLEMENTED (Layer 0.2)
*   **Framework:** TensorFlow Hub
*   **Exact model file:** Loaded via URL `https://tfhub.dev/google/yamnet/1`
*   **Purpose:** Environmental audio event classification (e.g., gunshots, screams).
*   **Input:** 15,600 samples at 16kHz (derived from 44.1kHz microphone input).
*   **Output:** Probabilities across YAMNet classes.
*   **Classes:** 521 audio event classes.
*   **Confidence Thresholds:** Mean score > 0.25.
*   **Inference Frequency:** Runs in a dedicated background thread, sleeping 0.5s between inferences.
*   **CPU/GPU:** Runs on default TF device (typically CPU).
*   **Fallback:** None. Disabled if initialization fails.
*   **Usage Location:** `yamnet_worker` thread.
*   **Threat Score Contribution:** Adds +50 if class contains "scream", "gunshot", "explosion". Adds +30 if class contains "shout", "yell", "glass", "siren", "groan".

### Whisper
*   **Status:** IMPLEMENTED (Layer 0.5 - Primary)
*   **Framework:** OpenAI Whisper
*   **Exact model file:** `tiny.en`
*   **Purpose:** Keyword spotting for SOS/distress.
*   **Input:** Audio captured from `speech_recognition` microphone.
*   **Output:** Transcribed text string.
*   **CPU/GPU:** Explicitly loaded on "cpu".
*   **Fallback:** Falls back to Google Speech Recognition, then PocketSphinx.
*   **Threat Score Contribution:** Adds +100 to the threat score globally if an SOS keyword is detected within the last 5.0 seconds.

### Google Speech Recognition / PocketSphinx
*   **Status:** FALLBACK
*   **Framework:** SpeechRecognition library
*   **Purpose:** Fallback SOS keyword spotting if Whisper fails to transcribe.

### YOLOv8 (Tracking)
*   **Status:** IMPLEMENTED
*   **Framework:** Ultralytics YOLO
*   **Exact model file:** `yolov8n.pt`
*   **Purpose:** Detect and track people in the video frame.
*   **Input:** RGB resized frame (800x600).
*   **Output:** Bounding boxes, class IDs, and Tracking IDs.
*   **Tracker:** `botsort.yaml` (Fallback to default tracker).
*   **Usage Location:** Main loop, per frame.

### Custom YOLOv8 (Weapon Detection)
*   **Status:** IMPLEMENTED
*   **Framework:** Ultralytics YOLO
*   **Exact model file:** `weapon_yolov8n.pt` (Falls back to `yolov8n.pt` if missing).
*   **Purpose:** Identify high and normal priority weapons.
*   **Input:** RGB resized frame (800x600).
*   **Classes:** gun, knife, scissors, baseball bat (or bat).
*   **Confidence Thresholds:** 0.25.
*   **Usage Location:** Main loop, per frame.
*   **Threat Score Contribution:** +80 for gun/knife. +40 for scissors/bat.

### DeepFace
*   **Status:** IMPLEMENTED (Layer 2.1 - Primary)
*   **Framework:** DeepFace
*   **Purpose:** Facial expression/emotion analysis.
*   **Input:** RGB cropped face region.
*   **Output:** Dominant emotion string.
*   **Classes:** angry, disgust, fear, surprise, happy, sad, neutral.
*   **Fallback:** MediaPipe Face Mesh heuristics.
*   **Threat Score Contribution:** +30 for ANGRY, +40 for THREAT (fear/surprise).

### MediaPipe Face Mesh
*   **Status:** FALLBACK
*   **Framework:** MediaPipe
*   **Purpose:** Geometric heuristic fallback for emotion detection. Calculates mouth width, mouth openness, and brow distance normalized by face width.
*   **Input:** RGB cropped person ROI.

### MediaPipe Pose
*   **Status:** IMPLEMENTED
*   **Framework:** MediaPipe
*   **Purpose:** Extract skeletal landmarks to determine physical kinetics (wrist velocity, hip drop).
*   **Input:** RGB cropped person ROI.

### MediaPipe Hands
*   **Status:** IMPLEMENTED
*   **Framework:** MediaPipe
*   **Purpose:** Determines if a tracked person has a closed fist.
*   **Input:** RGB cropped person ROI.

### MoViNet / R3D-18
*   **Status:** IMPLEMENTED (Layer 2.5)
*   **Framework:** TorchVision
*   **Exact model file:** `R3D_18_Weights.DEFAULT`
*   **Purpose:** Video action recognition to detect violence.
*   **Input:** 16-frame sequence buffer, each frame resized to 112x112, normalized using kinetics mean/std.
*   **Classes:** Kinetics 400 categories. Action keywords filtered for "punch", "slap", "fight", "kick", "wrestl", "headbutt", "striking", "assault", "hit".
*   **Confidence Thresholds:** Top probability > 0.15.
*   **Inference Frequency:** Runs every 15 global frames.
*   **Usage Location:** Main loop.
*   **Threat Score Contribution:** If score > 20, adds `(violence_score / 100.0) * 50`.

### InsightFace
*   **Status:** IMPLEMENTED
*   **Framework:** InsightFace
*   **Exact model file:** `buffalo_sc`
*   **Purpose:** Facial embedding generation for re-identification to prevent duplicate alerts.
*   **Input:** Cropped person ROI (target size 320x320).
*   **Output:** 512-dimensional normalized embedding vector.
*   **CPU/GPU:** CPUExecutionProvider.
*   **Fallback:** OpenCV Color HSV Histograms.

### HSV Histogram (Color)
*   **Status:** FALLBACK
*   **Framework:** OpenCV
*   **Purpose:** Fallback re-identification method if InsightFace fails to detect a face.

---

# 4. Threat Fusion Engine

The Threat Fusion Engine combines signals to calculate a threat score per tracked person (`p_id`).

**Scoring Inputs & Weights (Hard-coded constants in `THREAT_WEIGHTS`):**
*   **Persistence:** +10 (If tracked duration > 20 seconds)
*   **Emotion (Angry):** +30
*   **Emotion (Threat):** +40
*   **Kinetic Assault:** +50
*   **Proximity:** +20 (If bounding box area > 40% of the frame)
*   **Audio (High Risk):** +50
*   **Audio (Medium Risk):** +30
*   **Violence Action:** `(violence_score / 100.0) * 50` (if score > 20)
*   **SOS Detected:** +100 (If global SOS triggered within last 5 seconds)
*   **Weapon (High - Gun/Knife):** +80
*   **Weapon (Normal - Scissors/Bat):** +40

**Exact Formula Logic:**
```python
Threat Score = 0
if duration > 20: Threat Score += 10
if emotion == "ANGRY": Threat Score += 30
elif emotion == "THREAT": Threat Score += 40
if kinetic_assault: Threat Score += 50
if proximity > 0.4: Threat Score += 20
if audio_high_risk: Threat Score += 50
elif audio_medium_risk: Threat Score += 30
if violence_score > 20: Threat Score += int((violence_score / 100.0) * 50)
if sos_active: Threat Score += 100
if weapon == HIGH: Threat Score += 80
elif weapon == NORMAL: Threat Score += 40

Threat Score = max(0, min(Threat Score, 100))
```

### Fusion Design Risks
*   **Correlated signals & double-counting:** An angry person holding a knife while screaming triggers Emotion (+30), Weapon (+80), Audio (+50), and potentially Kinetics (+50) and Violence (+50). While capped at 100, the baseline triggers instantly.
*   **False positives through unrelated global state:** SOS audio (+100) or YAMNet audio (+50) are globally calculated. If an SOS happens in the background, *all* tracked persons immediately jump by +100 and escalate an alert, irrespective of their actual threat.
*   **Noisy modalities:** MediaPipe heuristics for kinetics depend heavily on accurate bounding boxes. Rapid, benign hand movements could trigger kinetic assault (+50).

---

# 5. Threat Levels

| Score / Condition | Threat Level | Action |
| ----------------- | ------------ | ------ |
| > 80, persisting for > 2.0s | Critical / High | Webhook/Twilio Alert (Call + SMS) + Flash UI |
| > 80, persisting for > 2.0s (Weapon/SOS) | Critical / High | Twilio Alert (Call + SMS) |
| > 80, persisting for > 2.0s (No Weapon/SOS)| Elevated / Normal | Twilio Alert (SMS only) |
| <= 80 | Monitoring | Update Dashboard State |

*Note: The code dynamically determines `priority="high"` based on whether the class name is a high priority weapon or SOS is detected, changing the escalation from SMS-only to SMS+Call.*

---

# 6. Audio Pipeline
**Path:**
1.  **Microphone Acquisition:** `sounddevice` stream started at 44.1kHz, 1 channel.
2.  **RMS Spike Detection:** Calculates RMS across incoming audio frames. Spikes are detected if RMS > 0.2 and RMS is greater than the rolling 5-step max history.
3.  **YAMNet:** Audio is resampled to 16kHz and appended to a `deque` of size 16000. When the buffer reaches 15600, it evaluates via YAMNet for class probabilities.
4.  **Speech Recognition:** Parallel thread using `speech_recognition` module. Dynamic energy threshold initialized at 300. Audio is listened to with a 3s timeout and 4s phrase limit.
5.  **Whisper:** Detected audio is passed to Whisper `tiny.en` for transcription. Fallback to Google Speech.
6.  **SOS Keyword Match:** String matching against `{"help", "sos", "emergency", "save me", "danger", "stop", "distress", "mayday", "police", "held", "health"}`. If matched, sets global state `sos_active` for 5 seconds.

### False Positive Scenarios (Risks)
*   **TV/Movie Audio & Music:** Extremely high risk. The microphone cannot distinguish between live audio and background media.
*   **Normal conversation containing keywords:** Saying "I need help with this math problem" will immediately trigger a global +100 Threat Score and likely escalate to Twilio SMS/Calls.

---

# 7. Visual Pipeline
**Camera Initialization:** OpenCV `VideoCapture(0)`. Flips video horizontally. Resizes output to 800x600.
**Framerate:** Uncapped `while True:` loop reading frames synchronously as fast as OpenCV permits.
**Tracking:** `YOLOv8.track(persist=True)` tracks people globally.
**Temporal Downsampling:** Pose/Face mesh processing only runs on a `roi_rgb` (cropped person) when `frame_count % 5 == 1` to save CPU.
**Weapon Association:** Proximity-based bounding box intersection. If a tracked person's bounding box intersects a detected weapon bounding box (with a +/- 60 pixel padding), the weapon is assigned to that person.

---

# 8. Weapon Detection
*   **Model Name:** `weapon_yolov8n.pt`
*   **Classes:** gun, knife, scissors, baseball bat
*   **Training Configuration:** Epochs=8, imgsz=416, batch=16 (defined in `train_model.py`)
*   **Confidence Threshold:** 0.25 inference threshold.
*   **Tracker:** Not tracked independently. Bounding boxes are generated statelessly per frame and spatially assigned to tracked persons.

**Training Pipeline:**
*   `build_dataset.py`: Scans temp folders (`temp_weapons_dataset`, etc.) and collects up to 250 distinct images per class by reading YOLO label files. Copies them to an 80/20 train/val split in `aegis_weapons_dataset` and generates `data.yaml`.
*   `update_knife_dataset.py`: Specifically processes Roboflow Universe knife datasets. Enforces exactly 1,000 distinct knife images by calculating MD5 hashes of the image binaries and verifying unique file stems.
*   `train_model.py`: Runs Ultralytics fine-tuning on `yolov8n.pt` using the generated `data.yaml`.
*   `upload_to_roboflow.py` / `upload_knives_to_roboflow.py`: Uploads the local curated images back to a cloud Roboflow project using the SDK and thread pools for concurrent uploads.

---

# 9. Dataset Engineering
*   **Dataset Sources:** External downloaded directories (`temp_weapons_dataset`, Roboflow Universe projects).
*   **Target Classes:** 0: gun, 1: knife, 2: scissors, 3: baseball bat.
*   **Image Count:** Target 1,000 for knives (via `update_knife_dataset.py`), 250 for others (via `build_dataset.py`).
*   **Train/Val Split:** 80% train, 20% validation.
*   **Duplicate Detection:** `update_knife_dataset.py` uses rigorous `hashlib.md5()` binary checks and filename stem tracking to prevent duplicates.
*   **Manifests:** `knife_manifest.json` is generated tracking source, MD5, and split.

---

# 10. Training
*   **Base Model:** YOLOv8 nano (`yolov8n.pt`)
*   **Pretrained Weights:** Yes
*   **Epochs:** 8
*   **Batch Size:** 16
*   **Image Size:** 416
*   **Optimizer:** Default Ultralytics optimizer (auto-selected)
*   **Learning Rate:** NOT MEASURED (default YOLOv8 parameters)
*   **Augmentation:** NOT MEASURED (default YOLOv8 augmentation pipeline)
*   **Hardware:** Forced `device="cpu"` in `train_model.py`.
*   **Evaluation Metrics:** NOT MEASURED (Metrics are printed by Ultralytics during training but not recorded by the scripts).

---

# 11. Performance & Benchmarking

| Metric         | Value | Status       |
| -------------- | ----: | ------------ |
| Video FPS      |   TBD | NOT MEASURED |
| YOLO latency   |   TBD | NOT MEASURED |
| Audio latency  |   TBD | NOT MEASURED |
| Fusion latency |   TBD | NOT MEASURED |
| Alert latency  |   TBD | NOT MEASURED |

*(The dashboard displays dynamic FPS from `aegis_state.json`, calculated via a 1.0-second accumulator block in `aeigs.py`.)*

---

# 12. Evaluation
**Component detection accuracy vs. overall threat detection accuracy:**
The system lacks an automated testing framework to validate the pipeline.

### AEGIS Metric Evaluation Plans
*   **Weapon Detection:** Precision, Recall, mAP@50 (Status: NOT YET MEASURED).
*   **Audio Detection:** False alarms/hour (Status: NOT YET MEASURED).
*   **SOS Detection:** Keyword precision, false activation rate (Status: NOT YET MEASURED).
*   **Action Recognition:** Accuracy (Status: NOT YET MEASURED).
*   **Overall AEGIS:** True Positives, False Alarms/hour, Detection Latency (Status: NOT YET MEASURED).

---

# 13. False Positive / False Negative Risks
*   **Knife in a kitchen / Scissors on a desk:** Will be detected as a weapon. If a person is tracked nearby, the spatial association will assign the weapon to them, adding +80 or +40 to their score.
*   **Someone saying "help" conversationally:** Will trigger Whisper, assign +100 globally, and generate an immediate SOS alert for all tracked persons.
*   **Angry facial expression without aggression:** DeepFace will flag "ANGRY", adding +30 score continuously as long as the expression is held.
*   **Fast hand movement:** Normal physical gestures could surpass the `WRIST_VEL_THRESHOLD` (0.05) and `HIP_DROP_THRESHOLD` (0.03), falsely flagging a kinetic assault (+50 score).
*   **Similar-looking people:** InsightFace Re-ID could falsely match two distinct people if their embeddings exceed the 0.60 similarity threshold, suppressing alerts for the second person.

---

# 14. Emotion Detection
*   **Model:** DeepFace (Primary) / MediaPipe Face Mesh (Fallback).
*   **Emotions:** angry, disgust -> ANGRY; fear, surprise -> THREAT; happy, sad, neutral.
*   **Threat Effect:** Adds +30 or +40 to the threat score.
*   **Limitations:** Facial expression classification is NOT proof of behavioral threat. DeepFace triggers frame-by-frame and can rapidly jump between states. This poses a significant design risk where a momentary grimace could push a score from 50 to 80, instantly triggering a Twilio call.

---

# 15. Re-Identification
*   **Purpose:** Prevents sending continuous SMS/Calls to Twilio for the same target over time.
*   **Model:** InsightFace (`buffalo_sc`) generating 512-dim embeddings.
*   **Matching Threshold:** Dot product similarity > 0.60.
*   **Fallback:** OpenCV Color HSV Histogram correlation > 0.85.
*   **Behavior:** If a tracked person hits the alert threshold (>80) and cooldown has passed (10s), the system compares their face crop against `known_threats_embeddings`. If a match is found, `is_duplicate = True` and the Twilio webhook is bypassed.
*   *(Risk: `known_threats_embeddings` is initialized as an empty list and currently never appended to in the code, rendering the duplicate prevention entirely inactive.)*

---

# 16. Alert / Escalation System
**Escalation Flow:**
1. Detection (Threat Score > 80)
2. Persistence Check (Time > `high_threat_start` + 2.0s)
3. Cooldown Check (Time > `last_alert_time` + 10.0s)
4. Re-ID Duplicate Check (Verify not in `known_threats_embeddings`)
5. Priority Check (High if Gun/Knife/SOS, else Normal)
6. Twilio Alert (Threaded function calling `client.messages.create` and optionally `client.calls.create`)
7. Update `last_alert_time`

**Configuration:** Relies entirely on `.env` (TWILIO_SID, TWILIO_AUTH, TWILIO_FROM, DESTINATION_PHONE).

---

# 17. Dashboard
*   **Architecture:** PySide6 out-of-process standalone script.
*   **State File:** Reads `aegis_state.json`.
*   **Refresh Rate:** 200ms (`QTimer`).
*   **Telemetry:** Reads and displays `fps`, `audio_rms`, `node_count`, `audio_event_label`, `violence_label`, `violence_score`, `sos_active`, `global_kinetic_assault`, and `active_targets` array.
*   **Stale Data Behavior:** The dashboard has no timestamp verification; it will happily display stale JSON data if `aeigs.py` crashes.

---

# 18. Failure Modes & Recovery

| Component | Failure | Current behavior | Recovery | Risk |
| --------- | ------- | ---------------- | -------- | ---- |
| Camera | Unplugged / Timeout | Checks if frame read > 3.0s | Twilio SMS sent ("Camera Offline") | High |
| YAMNet | Import/Load Fail | Audio event disabled | Continues without audio classification | Medium |
| Whisper | Import/Load Fail | `whisper_available = False` | Fallback to Google SpeechRec / Sphinx | Low |
| DeepFace | Import/Load Fail | `deepface_available = False` | Fallback to MediaPipe Face Mesh heuristics | Low |
| BoT-SORT | Tracker error | Exception caught | Fallback to default Ultralytics tracking | Low |
| InsightFace | Import/Load Fail | `insightface_available = False`| Fallback to HSV Histograms | Medium |

---

# 19. Security & Privacy
*   **Credentials:** Loaded via `python-dotenv`. Twilio Secrets and Destination phone are kept in `.env`.
*   **Telemetry Logs:** `aegis_state.json` is overwritten per frame, acting as a temporary file.
*   **Camera/Mic Data:** Processed entirely locally and ephemerally in RAM. Frame ring buffers cap at 16 frames. Audio buffers cap at 16,000 samples. No video or audio is saved to disk.

---

# 20. Resource Requirements
*   **Minimum/Recommended Hardware:** NOT BENCHMARKED.
*   **CPU-only behavior:** Models (YOLO, Whisper, YAMNet, MoViNet, MediaPipe) default to CPU in the codebase. This is an extremely heavy CPU pipeline.
*   **GPU behavior:** Not explicitly optimized for CUDA in the provided scripts (Whisper and Training explicitly call "cpu").

---

# 21. Dependencies
| Dependency | Version | Purpose | Required |
| ---------- | ------- | ------- | -------- |
| `ultralytics` | NOT VERIFIED | YOLOv8 Object Tracking / Weapon detection | Yes |
| `mediapipe` | NOT VERIFIED | Pose, Face, Hands | Yes |
| `torch` / `torchvision`| NOT VERIFIED | MoViNet Video Action Recognition | Yes |
| `sounddevice` | NOT VERIFIED | Audio RMS Stream | Optional |
| `tensorflow_hub`| NOT VERIFIED | YAMNet Loading | Optional |
| `whisper` | NOT VERIFIED | SOS Transcription | Optional |
| `SpeechRecognition`| NOT VERIFIED | Microphone wrapping & Fallback SOS | Yes |
| `twilio` | NOT VERIFIED | Webhook Escalation | Yes |
| `deepface` | NOT VERIFIED | Emotion Analysis | Optional |
| `insightface` | NOT VERIFIED | Re-ID Embeddings | Optional |
| `PySide6` | NOT VERIFIED | Dashboard GUI | Optional |

---

# 22. Project Structure
```text
AEGIS PRO/project1/
├── aeigs.py                     # Main multimodal threat detection loop
├── dashboard.py                 # Out-of-process telemetry GUI
├── build_dataset.py             # Assembles general weapons dataset
├── update_knife_dataset.py      # Cleans and hashes Roboflow knife dataset
├── train_model.py               # Fine-tunes YOLOv8n to weapon_yolov8n.pt
├── upload_to_roboflow.py        # Roboflow SDK integration for general dataset
├── upload_knives_to_roboflow.py # Roboflow SDK integration for knives
├── aegis_state.json             # Ephemeral IPC state file
├── data.yaml                    # YOLO dataset config (Generated)
├── knife_manifest.json          # Dataset integrity tracking (Generated)
└── .env                         # Secure configuration
```

---

# 23. Configuration
**SECURE SECRETS (via `.env`):**
*   `TWILIO_SID`
*   `TWILIO_AUTH`
*   `TWILIO_FROM`
*   `DESTINATION_PHONE`
*   `ROBOFLOW_API_KEY`

**NON-SENSITIVE CONFIGURATION (Hardcoded in `aeigs.py`):**
*   `AUDIO_SPIKE_THRESHOLD = 0.2`
*   `WRIST_VEL_THRESHOLD = 0.05`
*   `HIP_DROP_THRESHOLD = 0.03`
*   `THREAT_WEIGHTS = {...}`

---

# 24. Testing Strategy
*   No unit tests, integration tests, or mock files are present in the repository.
*   **Test Matrix:** Completely empty. (Status: NOT VERIFIED)

---

# 25. Known Limitations
*   **VERIFIED LIMITATION:** The Re-ID system fails to ever actually add tracked individuals to the `known_threats_embeddings` or `known_threats_histograms` lists. Duplicate alert suppression is functionally broken.
*   **VERIFIED LIMITATION:** Global Audio triggers (SOS, YAMNet) assign massive scores (100 and 50) to *all* currently tracked persons, regardless of their individual association to the audio event.
*   **POTENTIAL RISK:** Uncapped `while True` loop running heavy AI inference. On low-end hardware, this will result in frame drops and extreme latency, breaking the temporal calculations for velocity (which rely on `current_time - prev_time`).
*   **POTENTIAL RISK:** System attempts to process Whisper on CPU blocking the `sos_listener` thread for several seconds during transcription, missing concurrent SOS keywords.

---

# 26. Technical Debt
*   **Global State:** Extreme reliance on global variables (`audio_rms`, `audio_event_label`, `violence_score`, `yamnet_audio_buffer`) across threads without mutex locks, leading to race conditions.
*   **Hard-coded constants:** Thresholds and Twilio fallbacks are hardcoded.
*   **Blocking operations:** OpenCV `cap.read()` and multiple network/Twilio calls run without complete exception protection.
*   **Missing tests:** Zero automated test coverage.

---

# 27. Recommended Development Roadmap
*   **P0:** Fix the Re-ID assignment bug so targets are actually added to `known_threats_embeddings`, preventing infinite looping of Twilio calls. Implement Threading `Lock()` around global variables.
*   **P1:** Add asynchronous non-blocking queues for inference engines. Measure end-to-end latency and FPS under load.
*   **P2:** Establish a baseline testing framework (unit tests for the scoring fusion).
*   **P3:** Move hardcoded thresholds (Velocity, Threat Weights) to a JSON config file.
*   **P4:** GPU Acceleration optimization (CUDA execution providers).

---

# 28. Current System Status

| Area               | Status | Evidence |
| ------------------ | ------ | -------- |
| Camera pipeline    | VERIFIED | `cv2.VideoCapture` loop implemented. |
| Audio pipeline     | VERIFIED | Threaded `sounddevice` and `speech_recognition`. |
| Weapon detection   | VERIFIED | YOLO inference call and bbox intersection logic present. |
| Tracking           | VERIFIED | `model.track` logic implemented. |
| Emotion            | VERIFIED | DeepFace/MediaPipe extraction present. |
| Kinematics         | VERIFIED | Velocity logic present. |
| Action recognition | VERIFIED | MoViNet tensor logic present. |
| Re-identification  | PARTIALLY VERIFIED | Embeddings generated, but never stored. |
| Threat fusion      | VERIFIED | Aggregation logic present. |
| Dashboard          | VERIFIED | PySide6 JSON polling present. |
| Alerts             | VERIFIED | Twilio webhook call logic present. |
| Dataset pipeline   | VERIFIED | Dataset build/update scripts implemented. |
| Training pipeline  | VERIFIED | YOLO training script implemented. |
| Testing            | NOT IMPLEMENTED | No test files exist. |
| Benchmarking       | NOT VERIFIED | No performance measurement logging exists. |
