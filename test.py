import cv2
import sys
import os
import numpy as np
from tensorflow.keras.models import load_model
import requests        
import threading       
import time            

# ── Fix import path ──────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import MODEL_PATH, CONFIDENCE_THRESHOLD, SEQUENCE_LENGTH
from utils  import mediapipe_detection, extract_keypoints, draw_landmarks

# ── Settings ─────────────────────────────────────────────────────
ACTIONS      = ['hello', 'thankyou', 'no_sign']
THRESHOLD    = 0.85        # must be 85%+ confident to show prediction
HOLD_FRAMES  = 10          # must predict same sign 10 frames in a row

# ── Load model ───────────────────────────────────────────────────
print("Loading model...")
model = load_model(MODEL_PATH)
print("Model loaded!\n")
# ── Audio trigger (background thread, zero FPS impact) ───────────
_last_spoken_word = ""
_last_spoken_time = 0.0
_lock = threading.Lock()

def trigger_audio(word):
    global _last_spoken_word, _last_spoken_time
    with _lock:
        now = time.time()
        if word == _last_spoken_word and (now - _last_spoken_time) < 3.0:
            return
        _last_spoken_word = word
        _last_spoken_time = now
    def _send():
        try:
            requests.post("http://localhost:5000/speak",
                          json={"word": word}, timeout=2)
        except Exception as e:
            print(f"[Audio] Server offline: {e}")
    threading.Thread(target=_send, daemon=True).start()

# ── Start webcam ─────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Webcam not found!")
    sys.exit(1)

# ── Variables ────────────────────────────────────────────────────
sequence        = []       # stores last 30 frames of keypoints
current_sign    = ""       # sign currently shown on screen
prediction_counter = 0     # how many frames in a row same sign predicted

print("Webcam running... Press Q to quit.\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # ── Run MediaPipe ────────────────────────────────────────────
    hand_result, pose_result = mediapipe_detection(frame)
    draw_landmarks(frame, hand_result, pose_result)

    # ── Collect keypoints ────────────────────────────────────────
    keypoints = extract_keypoints(hand_result, pose_result)
    sequence.append(keypoints)
    sequence = sequence[-SEQUENCE_LENGTH:]   # keep only last 30 frames

    # ── Predict once we have 30 frames ───────────────────────────
    if len(sequence) == SEQUENCE_LENGTH:
        input_data   = np.expand_dims(sequence, axis=0)   # shape: (1, 30, 258)
        prediction   = model.predict(input_data, verbose=0)[0]
        confidence   = np.max(prediction)
        predicted_idx = np.argmax(prediction)

        if confidence >= THRESHOLD:
            predicted_sign = ACTIONS[predicted_idx]

            # ── Only show if same sign repeated 10 frames ────────
            if predicted_sign == current_sign:
                prediction_counter += 1
            else:
                current_sign       = predicted_sign
                prediction_counter = 1
        else:
            # confidence too low — clear the sign
            current_sign       = ""
            prediction_counter = 0

    # ── Draw UI on screen ────────────────────────────────────────

    # Top bar background
    cv2.rectangle(frame, (0, 0), (640, 70), (0, 0, 0), -1)

    # Show detected sign
    if current_sign and prediction_counter >= HOLD_FRAMES:
        trigger_audio(current_sign)              # ← ADD THIS LINE ONLY
        cv2.putText(frame, f'{current_sign.upper()}',
            (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
            1.6, (0, 255, 0), 3)
    else:
        cv2.putText(frame, 'Detecting...',
            (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
            1.2, (100, 100, 100), 2)

    # Show confidence bars for all 3 signs
    if len(sequence) == SEQUENCE_LENGTH:
        input_data = np.expand_dims(sequence, axis=0)
        probs = model.predict(input_data, verbose=0)[0]
        for i, (action, prob) in enumerate(zip(ACTIONS, probs)):
            bar_x   = 20
            bar_y   = 90 + i * 40
            bar_len = int(prob * 200)                      # max 200px wide
            color   = (0, 255, 0) if prob == max(probs) else (100, 100, 100)

            cv2.rectangle(frame, (bar_x, bar_y),
                (bar_x + bar_len, bar_y + 25), color, -1)
            cv2.putText(frame, f'{action}: {prob*100:.0f}%',
                (bar_x + 210, bar_y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # Quit instruction
    cv2.putText(frame, 'Press Q to quit',
        (450, 460), cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (100, 100, 100), 1)

    cv2.imshow('SignSpeaks — Live Detection', frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Closed.")

##"C:\Users\Administrator\Desktop\VsCode\Major Project\.venv\Scripts\python.exe" "c:/Users/Administrator/Desktop/VsCode/Major Project/tts_server.py" ##