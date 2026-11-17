# Project AEGIS - Real‑time Biometric Threat Detection (v2.1)
"""
Upgraded HUD with:
1. Acoustic Anomaly Detection (Layer 0)
2. Expanded Weapon Detection & Person Tracking (Layer 1)
3. Kinematic Heuristics & Emotion Analysis (Layer 2) - [RESTORED KINETIC ALERT]
4. Threat Level Logic: Persistence + Proximity + Emotion + Weapons.
5. MediaPipe Node Diagnostics.

Feature Updates (v2.2):
- Asynchronous Pipeline (Thread Decoupling)
- Inference Cascading (Region of Interest)
- Multi-Target Biometric Targeting
- Temporal Downsampling (Frame Skipping)
- Escalation Protocol (Webhooks)
"""

import cv2
import numpy as np
import threading
import time
from collections import deque
import requests
from twilio.rest import Client
import speech_recognition as sr
import os
import json
import argparse
from dotenv import load_dotenv
from scipy import signal as scipy_signal

load_dotenv(override=True)

cli_parser = argparse.ArgumentParser(description="Project AEGIS - Real-time Biometric Threat Detection")
cli_parser.add_argument("--phone", "-p", type=str, default=None, help="Destination phone number for alerts (e.g. +1234567890)")
args, _ = cli_parser.parse_known_args()

# ----------- Audio Monitoring (Layer 0) -----------
try:
    import sounddevice as sd
except ImportError:
    print("Warning: sounddevice not found. Audio monitoring disabled.")
    sd = None

audio_rms = 0.0
audio_spike = False
AUDIO_SPIKE_THRESHOLD = 0.2
AUDIO_RMS_HISTORY = deque(maxlen=5)
yamnet_audio_buffer = deque(maxlen=16000)

def audio_callback(indata, frames, time_info, status):
    global audio_rms, audio_spike, yamnet_audio_buffer
    if indata.shape[1] > 1:
        mono = np.mean(indata, axis=1)
    else:
        mono = indata[:, 0]
    rms = np.sqrt(np.mean(np.square(mono)))
    AUDIO_RMS_HISTORY.append(rms)
    audio_rms = rms
    if rms > AUDIO_SPIKE_THRESHOLD and (len(AUDIO_RMS_HISTORY) == 0 or rms > max(AUDIO_RMS_HISTORY)):
        audio_spike = True
    else:
        audio_spike = False
    num_out = int(len(mono) * 16000 / 44100)
    mono_16k = scipy_signal.resample(mono, num_out)
    yamnet_audio_buffer.extend(mono_16k.tolist())

if sd:
    try:
        audio_stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=44100)
        audio_stream.start()
    except Exception as e:
        print(f"Audio stream failed: {e}")
        sd = None

# ----------- YAMNet Audio Event Detection (Layer 0.2) -----------
audio_event_label = "NORMAL"
audio_event_score = 0.0

try:
    import tensorflow_hub as hub
    import csv
    print("[YAMNet] Loading YAMNet audio classifier model...")
    yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')
    yamnet_class_map_path = yamnet_model.class_map_path().numpy().decode('utf-8')
    yamnet_class_names = [row['display_name'] for row in csv.DictReader(open(yamnet_class_map_path))]
    yamnet_available = True
    print("[YAMNet] Model initialized successfully.")
except Exception as e:
    print(f"Warning: YAMNet initialization failed ({e}). Audio event detection disabled.")
    yamnet_model = None
    yamnet_class_names = []
    yamnet_available = False

def yamnet_worker():
    global audio_event_label, audio_event_score, yamnet_available
    if not yamnet_available or yamnet_model is None:
        return
    while True:
        try:
            time.sleep(0.5)
            if len(yamnet_audio_buffer) >= 15600:
                samples = np.array(list(yamnet_audio_buffer), dtype=np.float32)
                scores, _, _ = yamnet_model(samples)
                mean_scores = np.mean(scores, axis=0)
                top_idx = int(np.argmax(mean_scores))
                score = float(mean_scores[top_idx])
                label = yamnet_class_names[top_idx]
                
                if score > 0.25:
                    audio_event_label = label
                    audio_event_score = score
                else:
                    audio_event_label = "NORMAL"
                    audio_event_score = 0.0
        except Exception as e:
            print(f"[YAMNet] Processing error: {e}")

if yamnet_available:
    threading.Thread(target=yamnet_worker, daemon=True).start()

# ----------- SOS Keyword Spotting (Layer 0.5) -----------
sos_detected_time = 0
sos_last_keyword = ""
last_sos_alert_time = 0
SOS_KEYWORDS = {"help", "sos", "emergency", "save me", "danger", "stop", "distress", "mayday", "police", "held", "health"}

# Whisper Model Initialization (Primary Engine)
try:
    import whisper
    whisper_model = whisper.load_model("tiny.en", device="cpu")
    whisper_available = True
    print("[SOS Listener] Whisper tiny.en loaded successfully on CPU.")
except Exception as e:
    print(f"Warning: Whisper initialization failed ({e}). Speech recognition will use fallbacks.")
    whisper_model = None
    whisper_available = False

def sos_listener():
    global sos_detected_time, sos_last_keyword, whisper_available
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300
    recognizer.dynamic_energy_threshold = True
    recognizer.dynamic_energy_adjustment_damping = 0.15
    recognizer.dynamic_energy_ratio = 1.5
    
    try:
        with sr.Microphone() as source:
            print("[SOS Listener] Initializing Microphone & Adjusting for ambient noise...")
            recognizer.adjust_for_ambient_noise(source, duration=1.0)
            print(f"[SOS Listener] Active! Listening for keywords: {', '.join(sorted(SOS_KEYWORDS))}")
            while True:
                try:
                    audio = recognizer.listen(source, timeout=3, phrase_time_limit=4)
                    text = ""
                    # Primary engine: Whisper
                    if whisper_available and whisper_model is not None:
                        try:
                            raw_pcm = audio.get_raw_data(convert_rate=16000, convert_width=2)
                            np_audio = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
                            res = whisper_model.transcribe(np_audio, fp16=False, language="en")
                            text = res.get("text", "").strip().lower()
                        except Exception as w_err:
                            print(f"[SOS Listener] Whisper transcription error: {w_err}")

                    # Fallback engine: Google Speech Recognition / PocketSphinx
                    if not text:
                        try:
                            text = recognizer.recognize_google(audio).lower()
                        except (sr.UnknownValueError, sr.RequestError):
                            try:
                                text = recognizer.recognize_sphinx(audio).lower()
                            except Exception:
                                pass

                    if text:
                        print(f"[SOS Listener] Heard: '{text}'")
                        for kw in SOS_KEYWORDS:
                            if kw in text:
                                sos_detected_time = time.time()
                                sos_last_keyword = kw
                                print(f"\n[!] SOS KEYWORD DETECTED: '{kw.upper()}' in phrase: '{text}'!\n")
                                break
                except sr.WaitTimeoutError:
                    pass
                except Exception:
                    pass
    except Exception as e:
        print(f"[!] SOS Listener failed to start: {e}")

threading.Thread(target=sos_listener, daemon=True).start()

# ----------- Asynchronous Video Pipeline -----------
class VideoStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        self.ret, self.frame = self.stream.read()
        self.stopped = False
        self.lock = threading.Lock()
        
    def start(self):
        threading.Thread(target=self.update, args=(), daemon=True).start()
        return self
        
    def update(self):
        while not self.stopped:
            ret, frame = self.stream.read()
            with self.lock:
                self.ret = ret
                if ret:
                    self.frame = frame
                
    def read(self):
        with self.lock:
            if not self.ret:
                return False, None
            return self.ret, self.frame.copy()
            
    def stop(self):
        self.stopped = True
        self.stream.release()

# ----------- Twilio Call Credentials -----------
TWILIO_SID = os.getenv('TWILIO_SID')
TWILIO_AUTH = os.getenv('TWILIO_AUTH')
TWILIO_FROM = os.getenv('TWILIO_FROM')
DESTINATION_PHONE = args.phone if (args and args.phone) else os.getenv('DESTINATION_PHONE')
if DESTINATION_PHONE:
    print(f"[AEGIS] Emergency Alert Phone Number: {DESTINATION_PHONE}")
else:
    print("[AEGIS] Notice: DESTINATION_PHONE not set. Configure in .env or pass --phone to enable SMS/Call alerts.")

# ----------- Webhook Escalation (Twilio Call/SMS) -----------
def trigger_webhook(p_id, weapon, emotion, priority="high"):
    def _send():
        if not (TWILIO_SID and TWILIO_AUTH and TWILIO_FROM and DESTINATION_PHONE):
            print(f"[AEGIS Webhook] Twilio credentials or destination phone missing in .env; skipping escalation for ID: {p_id}")
            return
        try:
            client = Client(TWILIO_SID, TWILIO_AUTH)
            body = (
                f"🚨 SECURITY ALERT - Project AEGIS 🚨\n"
                f"⚠️ THREAT DETECTED!\n"
                f"👤 Target ID: {p_id}\n"
                f"🎭 Emotion: {emotion}\n"
                f"🔎 Detected Object: {weapon.upper()}\n"
                f"Priority: {priority.upper()}\n"
            )
            message = client.messages.create(
                body=body,
                from_=TWILIO_FROM,
                to=DESTINATION_PHONE
            )
            print(f"\n[!] TWILIO SMS SENT - ID: {p_id} (SID: {message.sid})\n")
            
            if priority == "high":
                twiml = (
                    f"<Response><Say voice='Polly.Matthew-Neural'>"
                    f"CRITICAL SECURITY ALERT! A high priority threat has been detected. "
                    f"Target ID {p_id} is displaying {emotion} behavior. "
                    f"Detected weapon: {weapon}. "
                    f"Immediate response is required."
                    f"</Say></Response>"
                )
                call = client.calls.create(
                    twiml=twiml,
                    from_=TWILIO_FROM,
                    to=DESTINATION_PHONE
                )
                print(f"\n[!] TWILIO CALL INITIATED - ID: {p_id} (SID: {call.sid})\n")
        except Exception as e:
            print(f"Twilio Escalation failed: {e}")
    threading.Thread(target=_send, daemon=True).start()

# ----------- AI Models (Layer 1 & 2) -----------
try:
    from ultralytics import YOLO
    import mediapipe as mp
except ImportError as e:
    raise ImportError(f"Missing dependencies: {e}. Install with 'pip install ultralytics mediapipe'")

# Initialize YOLOv8 with Tracking and Custom Trained Weapon Model
model = YOLO('yolov8n.pt')
weapon_model_file = 'weapon_yolov8n.pt' if os.path.exists('weapon_yolov8n.pt') else 'yolov8n.pt'
weapon_model = YOLO(weapon_model_file)
print(f"[Weapon AI] Initialized weapon detection engine: {weapon_model_file} | Classes: {weapon_model.names}")

HIGH_PRIORITY_WEAPONS = {"gun", "knife"}
NORMAL_PRIORITY_WEAPONS = {"scissors", "baseball bat", "bat"}
WEAPON_CLASSES = HIGH_PRIORITY_WEAPONS.union(NORMAL_PRIORITY_WEAPONS)
# (Removed DETECTED_CLASSES)

# Initialize MediaPipe
mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)

# ----------- MediaPipe Hands (Layer 2.2) -----------
try:
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)
    hands_available = True
    print("[MediaPipe Hands] Model initialized successfully.")
except Exception as e:
    print(f"Warning: MediaPipe Hands initialization failed ({e}). Hand tracking disabled.")
    hands = None
    hands_available = False

def is_closed_fist(hand_landmarks):
    w0 = hand_landmarks.landmark[0]
    m9 = hand_landmarks.landmark[9]
    palm_size = np.sqrt((w0.x - m9.x)**2 + (w0.y - m9.y)**2)
    if palm_size == 0: return False
    fingertip_indices = [8, 12, 16, 20]
    tip_dists = [np.sqrt((w0.x - hand_landmarks.landmark[idx].x)**2 + (w0.y - hand_landmarks.landmark[idx].y)**2) for idx in fingertip_indices]
    avg_tip_dist = np.mean(tip_dists)
    return (avg_tip_dist / palm_size) < 1.3

# ----------- MoViNet / Video Action Recognition (Layer 2.5) -----------
violence_score = 0.0
violence_label = "NORMAL"
frame_ring_buffer = deque(maxlen=16)
global_frame_count = 0
fps_counter = 0
fps_start_time = time.time()
current_fps = 0.0

try:
    import torch
    import torchvision.models.video as tv_video
    print("[MoViNet Action AI] Loading R3D-18 video action recognition model...")
    movinet_model = tv_video.r3d_18(weights=tv_video.R3D_18_Weights.DEFAULT).eval()
    movinet_categories = tv_video.R3D_18_Weights.DEFAULT.meta["categories"]
    VIOLENT_ACTION_KEYWORDS = {"punch", "slap", "fight", "kick", "wrestl", "headbutt", "striking", "assault", "hit"}
    VIOLENT_CLASS_INDICES = {idx for idx, cat in enumerate(movinet_categories) if any(kw in cat.lower() for kw in VIOLENT_ACTION_KEYWORDS)}
    movinet_available = True
    print(f"[MoViNet Action AI] Model initialized successfully with {len(VIOLENT_CLASS_INDICES)} action classes.")
except Exception as e:
    print(f"Warning: MoViNet / Video Action model initialization failed ({e}). Violence recognition disabled.")
    movinet_model = None
    movinet_available = False

# ----------- Kinetic & State Constants -----------
WRIST_VEL_THRESHOLD = 0.05
HIP_DROP_THRESHOLD = 0.03
person_tracking = {}  # Per-person multi-target data

# ----------- Appearance Re-ID & Camera Fault Tracking -----------
known_threats_embeddings = []  # Stores 512-dim facial embeddings of known threats
known_threats_histograms = []  # Fallback: Stores HS histograms of known threats

try:
    import insightface
    print("[InsightFace Re-ID] Initializing InsightFace face embedding model...")
    insightface_app = insightface.app.FaceAnalysis(name='buffalo_sc', providers=['CPUExecutionProvider'])
    insightface_app.prepare(ctx_id=0, det_size=(320, 320))
    insightface_available = True
    print("[InsightFace Re-ID] Model initialized successfully.")
except Exception as e:
    print(f"Warning: InsightFace initialization failed ({e}). Re-ID will fall back to color histogram matching.")
    insightface_app = None
    insightface_available = False

def compute_facial_embedding(image):
    if insightface_available and insightface_app is not None:
        try:
            faces = insightface_app.get(image)
            if len(faces) > 0:
                emb = faces[0].embedding
                norm = np.linalg.norm(emb)
                if norm > 0:
                    return emb / norm
        except Exception as e:
            print(f"[InsightFace Re-ID] Embedding calculation error: {e}")
    return None

def compute_color_hist(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist

last_successful_frame_time = time.time()
camera_fault_sms_sent = False
camera_fault_call_sent = False
flash_counter = 0

# ----------- DeepFace Emotion Engine (Layer 2.1) -----------
try:
    from deepface import DeepFace
    deepface_available = True
    print("[DeepFace Emotion AI] DeepFace model initialized successfully.")
except Exception as e:
    print(f"Warning: DeepFace initialization failed ({e}). Emotion analysis will fall back to MediaPipe face mesh heuristics.")
    deepface_available = False

# Emotion Heuristics using Face Mesh (Normalized by face width) [Fallback]
def get_emotion(landmarks):
    def dist(p1, p2):
        return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)
    
    face_width = dist(landmarks[234], landmarks[454])
    if face_width == 0: return "NEUTRAL"
    
    mouth_width = dist(landmarks[61], landmarks[291]) / face_width
    mouth_open = dist(landmarks[13], landmarks[14]) / face_width
    brow_dist = dist(landmarks[70], landmarks[336]) / face_width
    
    if mouth_width > 0.45 and mouth_open < 0.15: return "HAPPY"
    if mouth_open > 0.15 and brow_dist < 0.35: return "ANGRY"
    if brow_dist < 0.30: return "THREAT"
    if mouth_width < 0.30: return "SAD"
    return "NEUTRAL"

# --^--------- Threat Fusion Scoring Engine Weights (Layer 8) -----------
THREAT_WEIGHTS = {
    "persistence": 10,
    "emotion_angry": 30,
    "emotion_threat": 40,
    "kinetic_assault": 50,
    "proximity": 20,
    "audio_high_risk": 50,
    "audio_medium_risk": 30,
    "violence_action": 50,
    "sos": 100,
    "weapon_high": 80,
    "weapon_normal": 40
}

# ----------- Main Loop -----------
vs = VideoStream(0).start()
time.sleep(1.0) # Allow camera to warm up

print("Project AEGIS v2.1 Active. Press 'q' to quit.")

# Set up the window for Full Screen display
cv2.namedWindow("Project AEGIS HUD", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Project AEGIS HUD", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    ret, frame = vs.read()
    current_time = time.time()
    
    if not ret or frame is None:
        fault_duration = current_time - last_successful_frame_time
        if fault_duration > 3.0 and not camera_fault_sms_sent:
            trigger_webhook("SYSTEM", "Camera Offline > 3s", "N/A", priority="normal")
            camera_fault_sms_sent = True
        if fault_duration > 5.0 and not camera_fault_call_sent:
            trigger_webhook("SYSTEM", "Camera Offline > 5s", "N/A", priority="high")
            camera_fault_call_sent = True
        time.sleep(0.01)
        continue

    # Reset camera fault if frame is read
    last_successful_frame_time = current_time
    camera_fault_sms_sent = False
    camera_fault_call_sent = False

    # Flip Video Horizontally
    frame = cv2.flip(frame, 1)

    frame_resized = cv2.resize(frame, (800, 600))
    h, w, _ = frame_resized.shape
    rgb_frame = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

    global_frame_count += 1
    fps_counter += 1
    if current_time - fps_start_time >= 1.0:
        current_fps = fps_counter / (current_time - fps_start_time)
        fps_counter = 0
        fps_start_time = current_time

    # MoViNet Action AI Frame Buffer & Cascaded Inference (gated at frame_count % 15)
    frame_ring_buffer.append(cv2.resize(cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB), (112, 112)))
    if movinet_available and movinet_model is not None and len(frame_ring_buffer) == 16:
        if global_frame_count % 15 == 0:
            try:
                frames_np = np.stack(list(frame_ring_buffer), axis=0)
                frames_tensor = torch.from_numpy(frames_np).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
                kinetics_mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1)
                kinetics_std = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1)
                frames_tensor = (frames_tensor - kinetics_mean) / kinetics_std
                with torch.no_grad():
                    logits = movinet_model(frames_tensor)
                    probs = torch.softmax(logits, dim=1)[0]
                    top_idx = int(torch.argmax(probs))
                    top_prob = float(probs[top_idx])
                    
                    if top_idx in VIOLENT_CLASS_INDICES and top_prob > 0.15:
                        violence_score = float(top_prob * 100)
                        violence_label = movinet_categories[top_idx].upper()
                    else:
                        violence_score = 0.0
                        violence_label = "NORMAL"
            except Exception as v_err:
                print(f"[MoViNet Action AI] Processing error: {v_err}")

    # 1. YOLO Tracking (BoT-SORT Engine)
    try:
        results = model.track(frame_resized, persist=True, tracker="botsort.yaml", verbose=False)
    except Exception as track_err:
        print(f"[YOLO Tracker] BoT-SORT tracker error ({track_err}). Falling back to default tracker.")
        results = model.track(frame_resized, persist=True, verbose=False)
    
    node_count = 0
    highest_threat_emotion = "NEUTRAL"
    global_kinetic_assault = False
    
    sos_active = (current_time - sos_detected_time < 5.0)
    
    # 1.1 Custom Trained YOLO Weapon Detection Engine (Gun, Knife, Scissors, Baseball Bat)
    detected_weapons = []
    try:
        w_results = weapon_model.predict(frame_resized, conf=0.25, verbose=False)
        if len(w_results) > 0 and w_results[0].boxes is not None:
            for wb in w_results[0].boxes:
                w_cls_id = int(wb.cls[0])
                w_name = weapon_model.names[w_cls_id].lower()
                w_conf = float(wb.conf[0])
                wx1, wy1, wx2, wy2 = wb.xyxy[0].cpu().numpy().astype(int)
                detected_weapons.append({
                    "class": w_name,
                    "conf": w_conf,
                    "box": (wx1, wy1, wx2, wy2)
                })
                
                # Draw weapon on HUD
                if w_name in HIGH_PRIORITY_WEAPONS:
                    cv2.rectangle(frame_resized, (wx1, wy1), (wx2, wy2), (0, 0, 255), 4)
                    cv2.putText(frame_resized, f"CRITICAL WEAPON: {w_name.upper()} ({w_conf:.2f})", 
                                (wx1, max(20, wy1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                elif w_name in NORMAL_PRIORITY_WEAPONS:
                    cv2.rectangle(frame_resized, (wx1, wy1), (wx2, wy2), (0, 165, 255), 3)
                    cv2.putText(frame_resized, f"WEAPON: {w_name.upper()} ({w_conf:.2f})", 
                                (wx1, max(20, wy1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    except Exception as w_err:
        pass

    # Standalone SOS Alert (Trigger webhook & flash even if no target box tracked)
    if sos_active and (current_time - last_sos_alert_time > 10.0):
        flash_counter = 15
        trigger_webhook("AUDIO_SENSOR", f"SOS Keyword ({sos_last_keyword.upper()})", "N/A", priority="high")
        last_sos_alert_time = current_time
    
    # 3. Threat Assessment Engine & Multi-Target Logic
    if len(results) > 0 and results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes
        ids = boxes.id.int().cpu().tolist()
        
        for i, p_id in enumerate(ids):
            cls_id = int(boxes.cls[i])
            class_name = model.names[cls_id].lower()
            
            if class_name not in WEAPON_CLASSES and class_name != "person":
                continue
                
            is_person = (class_name == "person")
            
            if p_id not in person_tracking:
                person_tracking[p_id] = {
                    "start_time": current_time,
                    "last_seen": current_time,
                    "threat": 0,
                    "emotion": "NEUTRAL",
                    "prev_wrist": None,
                    "prev_hip_y": None,
                    "prev_time": current_time,
                    "kinetic_assault_detected": False,
                    "frame_count": 0,
                    "high_threat_start": None,
                    "last_alert_time": 0,
                    "weapon": class_name,
                    "is_person": is_person
                }
            
            p_data = person_tracking[p_id]
            p_data["last_seen"] = current_time
            
            duration = current_time - p_data["start_time"]
            
            # Proximity Logic
            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
            box_area = (x2 - x1) * (y2 - y1)
            frame_area = w * h
            proximity = box_area / frame_area
            
            threat_score = 10 if duration > 20 else 0

            # Link any detected weapon in scene to this person
            for dw in detected_weapons:
                dw_name = dw["class"]
                wx1, wy1, wx2, wy2 = dw["box"]
                if not (x2 < wx1 - 60 or x1 > wx2 + 60 or y2 < wy1 - 60 or y1 > wy2 + 60):
                    p_data["weapon"] = dw_name
            
            if is_person:
                p_data["frame_count"] += 1
                
                # 2 & 4. Inference Cascading & Temporal Downsampling
                if p_data["frame_count"] % 5 == 1:
                    pad = 20
                    px1 = max(0, x1 - pad)
                    py1 = max(0, y1 - pad)
                    px2 = min(w, x2 + pad)
                    py2 = min(h, y2 + pad)
                    
                    roi_rgb = rgb_frame[py1:py2, px1:px2]
                    roi_h, roi_w, _ = roi_rgb.shape
                    
                    if roi_h > 10 and roi_w > 10:
                        pose_results = pose.process(roi_rgb)
                        face_results = face_mesh.process(roi_rgb)
                        
                        closed_fist_detected = False
                        if hands_available and hands is not None:
                            try:
                                hand_results = hands.process(roi_rgb)
                                if hand_results.multi_hand_landmarks:
                                    for h_landmarks in hand_results.multi_hand_landmarks:
                                        node_count += len(h_landmarks.landmark)
                                        if is_closed_fist(h_landmarks):
                                            closed_fist_detected = True
                                        for lm in h_landmarks.landmark:
                                            lx = px1 + int(lm.x * roi_w)
                                            ly = py1 + int(lm.y * roi_h)
                                            cv2.circle(frame_resized, (lx, ly), 2, (255, 255, 0), -1)
                            except Exception as h_err:
                                print(f"[MediaPipe Hands] Processing error: {h_err}")

                        p_data["kinetic_assault_detected"] = False
                        
                        if pose_results.pose_landmarks:
                            node_count += len(pose_results.pose_landmarks.landmark)
                            landmarks = pose_results.pose_landmarks.landmark
                            wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
                            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
                            right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]
                            
                            # Map coordinates back to full frame
                            wrist_pt = (px1 + int(wrist.x * roi_w), py1 + int(wrist.y * roi_h))
                            hip_y_now = py1 + (left_hip.y + right_hip.y) / 2.0 * roi_h
                            
                            prev_w = p_data["prev_wrist"]
                            prev_hy = p_data["prev_hip_y"]
                            prev_t = p_data["prev_time"]
                            
                            if prev_w is not None and prev_hy is not None and prev_t is not None:
                                dt = current_time - prev_t
                                if dt > 0:
                                    vel = np.linalg.norm(np.array(wrist_pt) - np.array(prev_w)) / max(h, w) / dt
                                    hip_drop_vel = (hip_y_now - prev_hy) / dt
                                    # Augment wrist-velocity + hip-drop with wrist-velocity + closed fist
                                    if (vel > WRIST_VEL_THRESHOLD and hip_drop_vel > HIP_DROP_THRESHOLD) or (vel > WRIST_VEL_THRESHOLD and closed_fist_detected):
                                        p_data["kinetic_assault_detected"] = True

                            p_data["prev_wrist"] = wrist_pt
                            p_data["prev_hip_y"] = hip_y_now
                            p_data["prev_time"] = current_time

                            # --- Draw Skeleton Nodes and Connections ---
                            global_landmarks = {}
                            for idx, lm in enumerate(landmarks):
                                lx = px1 + int(lm.x * roi_w)
                                ly = py1 + int(lm.y * roi_h)
                                global_landmarks[idx] = (lx, ly)
                                # Draw individual node
                                cv2.circle(frame_resized, (lx, ly), 3, (0, 255, 255), -1)
                            
                            # Draw connections between nodes
                            for connection in mp_pose.POSE_CONNECTIONS:
                                start_idx, end_idx = connection
                                if start_idx in global_landmarks and end_idx in global_landmarks:
                                    cv2.line(frame_resized, global_landmarks[start_idx], global_landmarks[end_idx], (0, 255, 0), 2)

                        if face_results.multi_face_landmarks:
                            node_count += len(face_results.multi_face_landmarks[0].landmark)
                            
                            deepface_emotion = None
                            if deepface_available:
                                try:
                                    face_lm = face_results.multi_face_landmarks[0].landmark
                                    xs = [lm.x * roi_w for lm in face_lm]
                                    ys = [lm.y * roi_h for lm in face_lm]
                                    fx1, fx2 = max(0, int(min(xs)) - 10), min(roi_w, int(max(xs)) + 10)
                                    fy1, fy2 = max(0, int(min(ys)) - 10), min(roi_h, int(max(ys)) + 10)
                                    face_crop_rgb = roi_rgb[fy1:fy2, fx1:fx2]
                                    if face_crop_rgb.shape[0] > 10 and face_crop_rgb.shape[1] > 10:
                                        face_crop_bgr = cv2.cvtColor(face_crop_rgb, cv2.COLOR_RGB2BGR)
                                        res = DeepFace.analyze(face_crop_bgr, actions=['emotion'], enforce_detection=False, detector_backend='skip', silent=True)
                                        if res and isinstance(res, list) and len(res) > 0:
                                            dom_emo = res[0].get('dominant_emotion', '').lower()
                                            if dom_emo in ['angry', 'disgust']:
                                                deepface_emotion = "ANGRY"
                                            elif dom_emo in ['fear', 'surprise']:
                                                deepface_emotion = "THREAT"
                                            elif dom_emo == 'happy':
                                                deepface_emotion = "HAPPY"
                                            elif dom_emo == 'sad':
                                                deepface_emotion = "SAD"
                                            elif dom_emo == 'neutral':
                                                deepface_emotion = "NEUTRAL"
                                except Exception:
                                    pass

                            if deepface_emotion is not None:
                                p_data["emotion"] = deepface_emotion
                            else:
                                p_data["emotion"] = get_emotion(face_results.multi_face_landmarks[0].landmark)
                            
                            # Draw cascaded points mapped to global
                            for landmark in face_results.multi_face_landmarks[0].landmark[::10]:
                                lx = px1 + int(landmark.x * roi_w)
                                ly = py1 + int(landmark.y * roi_h)
                                cv2.circle(frame_resized, (lx, ly), 1, (0, 255, 0), -1)

            # Weighted Threat-Fusion Engine (Layer 8)
            threat_score = 0
            if duration > 20:
                threat_score += THREAT_WEIGHTS.get("persistence", 10)

            if p_data["emotion"] == "ANGRY":
                threat_score += THREAT_WEIGHTS.get("emotion_angry", 30)
            elif p_data["emotion"] == "THREAT":
                threat_score += THREAT_WEIGHTS.get("emotion_threat", 40)

            if p_data["kinetic_assault_detected"]:
                threat_score += THREAT_WEIGHTS.get("kinetic_assault", 50)
                global_kinetic_assault = True

            if proximity > 0.4:
                threat_score += THREAT_WEIGHTS.get("proximity", 20)

            if audio_event_label != "NORMAL":
                lbl_lower = audio_event_label.lower()
                if any(h in lbl_lower for h in ["scream", "gunshot", "explosion"]):
                    threat_score += THREAT_WEIGHTS.get("audio_high_risk", 50)
                elif any(h in lbl_lower for h in ["shout", "yell", "glass", "siren", "groan"]):
                    threat_score += THREAT_WEIGHTS.get("audio_medium_risk", 30)

            if violence_score > 20:
                threat_score += int((violence_score / 100.0) * THREAT_WEIGHTS.get("violence_action", 50))

            if sos_active:
                threat_score += THREAT_WEIGHTS.get("sos", 100)
                p_data["weapon"] = f"SOS ({sos_last_keyword.upper()})"

            active_weapon = p_data.get("weapon", class_name)
            if class_name in HIGH_PRIORITY_WEAPONS or active_weapon in HIGH_PRIORITY_WEAPONS:
                p_data["weapon"] = active_weapon if active_weapon in HIGH_PRIORITY_WEAPONS else class_name
                threat_score += THREAT_WEIGHTS.get("weapon_high", 80)
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 0, 255), 4)
            elif class_name in NORMAL_PRIORITY_WEAPONS or active_weapon in NORMAL_PRIORITY_WEAPONS:
                p_data["weapon"] = active_weapon if active_weapon in NORMAL_PRIORITY_WEAPONS else class_name
                threat_score += THREAT_WEIGHTS.get("weapon_normal", 40)
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 165, 255), 3)

            threat_score = max(0, min(threat_score, 100))
            p_data["threat"] = threat_score
            
            # Update HUD general values
            if threat_score > 50 and p_data["emotion"] != "NEUTRAL":
                highest_threat_emotion = p_data["emotion"]
            elif highest_threat_emotion == "NEUTRAL":
                highest_threat_emotion = p_data["emotion"]
                
            # 5. Escalation Protocol (Webhooks & Re-ID & Flashing)
            if threat_score > 80:
                if p_data["high_threat_start"] is None:
                    p_data["high_threat_start"] = current_time
                elif current_time - p_data["high_threat_start"] > 2.0:
                    # 10 second cooldown for alerts
                    if current_time - p_data["last_alert_time"] > 10.0:
                        is_duplicate = False
                        current_emb = None
                        current_hist = None
                        if is_person and w > 0 and h > 0:
                            # Re-ID Check via InsightFace embeddings (with histogram fallback)
                            person_roi = frame_resized[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                            if person_roi.shape[0] > 10 and person_roi.shape[1] > 10:
                                current_emb = compute_facial_embedding(person_roi)
                                if current_emb is not None:
                                    for known_emb in known_threats_embeddings:
                                        similarity = float(np.dot(current_emb, known_emb))
                                        if similarity > 0.60:
                                            is_duplicate = True
                                            break
                                else:
                                    current_hist = compute_color_hist(person_roi)
                                    for known_hist in known_threats_histograms:
                                        similarity = cv2.compareHist(current_hist, known_hist, cv2.HISTCMP_CORREL)
                                        if similarity > 0.85:
                                            is_duplicate = True
                                            break
                                
                        if not is_duplicate:
                            priority = "high" if class_name in HIGH_PRIORITY_WEAPONS or "SOS" in p_data["weapon"] else "normal"
                            if priority == "high":
                                flash_counter = 15  # Flash for 15 frames
                            trigger_webhook(p_id, p_data["weapon"], p_data["emotion"], priority=priority)
                            p_data["last_alert_time"] = current_time
                            if current_emb is not None:
                                known_threats_embeddings.append(current_emb)
                            elif current_hist is not None:
                                known_threats_histograms.append(current_hist)
            else:
                p_data["high_threat_start"] = None

            # Visual Overlays
            color = (0, 255, 0) if threat_score < 40 else (0, 165, 255) if threat_score < 75 else (0, 0, 255)
            cv2.rectangle(frame_resized, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name.upper()} | ID:{p_id} | THR:{threat_score}%"
            cv2.putText(frame_resized, label, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            if is_person:
                cv2.putText(frame_resized, f"EMO:{p_data['emotion']}", (x1, y2 + 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            
            if threat_score > 80:
                cv2.putText(frame_resized, "!!! HIGH THREAT BREACH !!!", (w//2 - 150, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        # Cleanup stale tracks
        stale_ids = [k for k, v in person_tracking.items() if current_time - v["last_seen"] > 2.0]
        for k in stale_ids:
            del person_tracking[k]

    # Render Flash Effect
    if flash_counter > 0:
        flash_colors = [(255, 255, 255), (0, 0, 255), (255, 0, 0)]  # White, Red, Blue
        flash_color = flash_colors[flash_counter % 3]
        overlay = frame_resized.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), flash_color, -1)
        cv2.addWeighted(overlay, 0.5, frame_resized, 0.5, 0, frame_resized)
        flash_counter -= 1

    # 4. HUD
    cv2.rectangle(frame_resized, (0,0), (320, 170), (0,0,0), -1)
    cv2.putText(frame_resized, f"RMS: {audio_rms:.3f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame_resized, f"FPS: {current_fps:.1f}", (220, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame_resized, f"NODES: {node_count}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(frame_resized, f"EXPRESSION: {highest_threat_emotion}", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    cv2.putText(frame_resized, f"AUDIO EVENT: {audio_event_label.upper()}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 200), 2)
    cv2.putText(frame_resized, f"VIOLENCE: {violence_label} ({int(violence_score)}%)", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 2)
    
    if sos_active:
        cv2.putText(frame_resized, f"[SOS: {sos_last_keyword.upper()}]", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    elif global_kinetic_assault:
        cv2.putText(frame_resized, "[KINETIC ASSAULT DETECTED]", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    elif audio_spike:
        cv2.putText(frame_resized, "[ACOUSTIC ANOMALY]", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

    # Phase 9: Telemetry Export for Out-of-Process PySide6 Dashboard
    try:
        telemetry = {
            "timestamp": current_time,
            "audio_rms": float(audio_rms),
            "audio_event_label": audio_event_label,
            "violence_label": violence_label,
            "violence_score": float(violence_score),
            "node_count": node_count,
            "highest_threat_emotion": highest_threat_emotion,
            "sos_active": sos_active,
            "global_kinetic_assault": global_kinetic_assault,
            "fps": round(current_fps, 1),
            "active_targets": [
                {
                    "p_id": tid,
                    "threat": tdata.get("threat", 0),
                    "emotion": tdata.get("emotion", "NEUTRAL"),
                    "weapon": str(tdata.get("weapon", "none")),
                    "is_person": bool(tdata.get("is_person", True))
                } for tid, tdata in person_tracking.items()
            ]
        }
        with open("aegis_state.json", "w") as f:
            json.dump(telemetry, f)
    except Exception:
        pass

    cv2.imshow("Project AEGIS HUD", frame_resized)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

# Cleanup
vs.stop()
cv2.destroyAllWindows()
if sd: audio_stream.stop()
pose.close()
face_mesh.close()
print("System Shutdown.")
