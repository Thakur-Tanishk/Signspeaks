# ═══════════════════════════════════════════════════════════════════
#  app.py  —  SignSpeaks Web Server  (Performance Edition)
#
#  WHAT CHANGED FROM OLD VERSION:
#  Old: ONE thread doing camera + MediaPipe + LSTM + encode = ~7fps
#  New: TWO threads:
#    Thread 1 (capture_loop) — camera only, runs at 30fps, stream is smooth
#    Thread 2 (inference_loop) — ML only, runs at 10-15fps, doesn't block stream
#
#  KEY FIX: model.predict() is now OUTSIDE state.lock.
#  Old: lock held for 80-150ms during LSTM → stream froze every prediction
#  New: lock held for <1ms only during state reads/writes
# ═══════════════════════════════════════════════════════════════════

import threading
import time
import sys
import os
from collections import deque   # deque auto-trims: no need to slice a list every frame

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import MODEL_PATH, SEQUENCE_LENGTH, ACTIONS, CONFIDENCE_THRESHOLD, CONSISTENCY_FRAMES, COOLDOWN_SECONDS
from utils  import mediapipe_detection, extract_keypoints, draw_landmarks

app = Flask(__name__)

# ── Pull tuning constants from config (single source of truth) ────
DETECTION_THRESHOLD = CONFIDENCE_THRESHOLD   # 0.80
HOLD_FRAMES         = CONSISTENCY_FRAMES     # 6
COOLDOWN            = COOLDOWN_SECONDS       # 1.5


# ═══════════════════════════════════════════════════════════════════
#  SHARED STATE
#  Both threads read/write this.
#  Lock is held for MILLISECONDS only (never during slow ML ops).
# ═══════════════════════════════════════════════════════════════════
class AppState:
    def __init__(self):
        self.lock = threading.Lock()

        # ── Video ─────────────────────────────────────────────────
        self.raw_frame   = None    # latest BGR frame from webcam (numpy array)
        self.frame_jpeg  = None    # latest JPEG bytes for browser streaming

        # ── Detection ─────────────────────────────────────────────
        self.is_detecting  = False
        # deque(maxlen=N) automatically drops oldest item when full.
        # No more: sequence = sequence[-30:]  which creates a new list every frame.
        self.sequence      = deque(maxlen=SEQUENCE_LENGTH)
        self.current_sign  = ""
        self.confidence    = 0.0
        self.hold_counter  = 0

        # ── Transcription ──────────────────────────────────────────
        self.transcription    = []
        self.last_added_word  = ""
        self.last_added_time  = 0.0

        self.actions_list = list(ACTIONS)


state = AppState()
model = None   # loaded once at startup


# ═══════════════════════════════════════════════════════════════════
#  LOAD MODEL
# ═══════════════════════════════════════════════════════════════════
def load_model():
    global model
    try:
        from tensorflow.keras.models import load_model as keras_load
        print("[SignSpeaks] Loading model ...")
        model = keras_load(MODEL_PATH)
        print(f"[SignSpeaks] ✓ Model ready — signs: {state.actions_list}")
    except FileNotFoundError:
        print(f"[SignSpeaks] ⚠  No model at: {MODEL_PATH}  — run train.py first")
    except Exception as e:
        print(f"[SignSpeaks] ⚠  Model load failed: {e}")


# ═══════════════════════════════════════════════════════════════════
#  THREAD 1 — CAPTURE LOOP
#
#  Job: read frames from webcam, encode to JPEG, store for streaming.
#  Speed: as fast as the camera allows (~30fps for most USB webcams).
#  This thread NEVER touches MediaPipe or the model.
#  Result: the browser always gets a fresh frame. Stream is smooth.
# ═══════════════════════════════════════════════════════════════════
def capture_loop():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[SignSpeaks] ERROR: Webcam not found!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS,          30)
    # KEY: keeps only the latest frame in buffer.
    # Without this, OpenCV queues up stale frames → stream is always delayed.
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    print("[SignSpeaks] ✓ Webcam open (capture thread)")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)   # mirror so signing feels natural

        # Store raw frame for inference thread (no copy — inference thread is read-only)
        with state.lock:
            state.raw_frame = frame

        # Make a display copy and draw HUD on it
        display = frame.copy()
        _draw_hud(display)

        # Encode to JPEG — this takes ~3-5ms, acceptable in capture thread
        ok, buf = cv2.imencode('.jpg', display, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with state.lock:
                state.frame_jpeg = buf.tobytes()

        # No sleep — run at maximum camera speed

    cap.release()


# ═══════════════════════════════════════════════════════════════════
#  THREAD 2 — INFERENCE LOOP
#
#  Job: take the latest frame, run MediaPipe + LSTM, update results.
#  Speed: limited by MediaPipe + LSTM (~50-100ms each pass = ~10-15fps)
#  This thread does NOT encode video — it never touches frame_jpeg.
#  CRITICAL: model.predict() runs OUTSIDE state.lock.
#            Lock is only held for <1ms to read/write simple variables.
# ═══════════════════════════════════════════════════════════════════
def inference_loop():
    print("[SignSpeaks] ✓ Inference thread started")

    while True:
        # ── Step 1: Check if we should run (brief lock) ───────────
        with state.lock:
            should_run = state.is_detecting and model is not None
            frame      = state.raw_frame   # get reference to latest frame

        if not should_run or frame is None:
            time.sleep(0.03)   # sleep when idle, saves CPU
            continue

        # ── Step 2: Run MediaPipe — OUTSIDE lock (~20-40ms) ───────
        # We don't hold the lock here. The capture thread might update
        # raw_frame while we're running MediaPipe on the old one.
        # That's fine — we'll use the next frame next iteration.
        try:
            hand_result, pose_result = mediapipe_detection(frame)
            keypoints = extract_keypoints(hand_result, pose_result)
        except Exception as e:
            print(f"[MediaPipe] Frame error (skipping): {e}")
            continue

        # ── Step 3: Update sequence buffer (brief lock) ───────────
        with state.lock:
            state.sequence.append(keypoints)
            # deque(maxlen=30) auto-drops oldest — no slicing needed
            is_full   = len(state.sequence) == SEQUENCE_LENGTH
            seq_copy  = np.array(state.sequence) if is_full else None

        # ── Step 4: Run LSTM — OUTSIDE lock (~50-100ms) ───────────
        # THIS IS THE KEY FIX.
        # Old code held the lock here → stream froze every 100ms.
        # Now the lock is free → capture thread keeps streaming smoothly.
        if seq_copy is not None:
            inp   = np.expand_dims(seq_copy, axis=0)   # shape: (1, 30, 258)
            probs = model.predict(inp, verbose=0)[0]   # the slow part — lock-free

            # ── Step 5: Update prediction results (brief lock) ────
            with state.lock:
                _update_prediction(probs)


def _update_prediction(probs):
    """
    Processes one prediction result.
    Updates state.current_sign, hold_counter, transcription.
    MUST be called with state.lock already held.
    """
    conf = float(np.max(probs))
    idx  = int(np.argmax(probs))

    if conf >= DETECTION_THRESHOLD:
        sign = state.actions_list[idx]

        # no_sign = the model is actively saying "nothing happening"
        # Reset everything — acts as a hard suppressor of false positives
        if sign == 'no_sign':
            state.current_sign = ""
            state.hold_counter = 0
            state.confidence   = 0.0
            return

        # Track consecutive frames with same sign
        if sign == state.current_sign:
            state.hold_counter += 1
        else:
            # New sign detected — reset counter
            state.current_sign = sign
            state.hold_counter = 1

        state.confidence = conf

        # Confirm when hold threshold is reached (exactly once per detection)
        if state.hold_counter == HOLD_FRAMES:
            _confirm_sign(sign)

    else:
        # Below confidence threshold — clear state
        state.current_sign = ""
        state.hold_counter = 0
        state.confidence   = 0.0


def _confirm_sign(sign):
    """
    Adds a confirmed sign to the transcription history.
    Applies cooldown to prevent rapid-fire repetition.
    MUST be called with state.lock already held.
    """
    now = time.time()
    same_word   = (sign == state.last_added_word)
    in_cooldown = (now - state.last_added_time < COOLDOWN)

    if same_word and in_cooldown:
        return   # too soon to add the same word again

    state.transcription.append({
        "word": sign,
        "ts"  : time.strftime("%H:%M:%S")
    })
    state.last_added_word = sign
    state.last_added_time = now
    print(f"[SignSpeaks] ✓ Confirmed: {sign.upper()}  ({state.confidence*100:.0f}%)")


def _draw_hud(frame):
    """
    Draws the status overlay on a frame.
    Called by capture_loop on the display copy — not the raw frame.
    Reads state WITHOUT holding lock (brief read, minor race condition
    is acceptable for a display element).
    """
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 56), (6, 8, 14), -1)
    cv2.addWeighted(bar, 0.78, frame, 0.22, 0, frame)

    # Read state values (no lock — display glitch is not a crash)
    is_det  = state.is_detecting
    sign    = state.current_sign
    counter = state.hold_counter

    if is_det:
        # Pulsing REC dot
        cv2.circle(frame, (w - 24, 24), 10, (0, 30, 220), -1)
        cv2.circle(frame, (w - 24, 24), 10, (40, 80, 255), 2)
        cv2.putText(frame, "REC", (w - 70, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 100, 255), 1)

        if sign and counter >= HOLD_FRAMES:
            cv2.putText(frame, sign.upper(),
                        (16, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, (40, 255, 130), 2)
        else:
            cv2.putText(frame, "Scanning...",
                        (16, 38), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (80, 90, 100), 1)
    else:
        cv2.putText(frame, "  Press START to begin",
                    (16, 36), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (60, 65, 80), 1)


# ═══════════════════════════════════════════════════════════════════
#  FLASK ROUTES
# ═══════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    """
    MJPEG stream to the browser <img> tag.
    Reads from state.frame_jpeg which capture_loop updates at 30fps.
    Uses time.sleep(0.016) to push frames to browser at ~60fps timing.
    (Actual FPS is capped by the webcam's 30fps output.)
    """
    def generate():
        while True:
            with state.lock:
                frame = state.frame_jpeg

            if frame is not None:
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n'
                    + frame +
                    b'\r\n'
                )
            time.sleep(0.016)   # 60Hz push rate to browser

    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/start', methods=['POST'])
def start():
    with state.lock:
        state.is_detecting = True
        state.sequence.clear()   # deque.clear() — no new list created
        state.current_sign = ""
        state.hold_counter = 0
        state.confidence   = 0.0
    return jsonify({"ok": True})


@app.route('/stop', methods=['POST'])
def stop():
    with state.lock:
        state.is_detecting = False
        state.current_sign = ""
        state.hold_counter = 0
        state.confidence   = 0.0
    return jsonify({"ok": True})


@app.route('/status')
def status():
    with state.lock:
        confirmed = (state.current_sign and
                     state.hold_counter >= HOLD_FRAMES)
        return jsonify({
            "is_detecting"  : state.is_detecting,
            "sign"          : state.current_sign if confirmed else "",
            "confidence"    : round(state.confidence * 100, 1),
            "hold_counter"  : state.hold_counter,
            "hold_required" : HOLD_FRAMES,
            "transcription" : state.transcription[-200:]
        })


@app.route('/clear', methods=['POST'])
def clear():
    with state.lock:
        state.transcription   = []
        state.last_added_word = ""
    return jsonify({"ok": True})


# ═══════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    load_model()

    # Start both background threads
    threading.Thread(target=capture_loop,   daemon=True, name="Capture").start()
    threading.Thread(target=inference_loop, daemon=True, name="Inference").start()

    print("\n" + "═" * 50)
    print("  🤟 SignSpeaks is running!")
    print("  Open your browser → http://localhost:5001")
    print("  Press  Ctrl+C  to stop")
    print("═" * 50 + "\n")

    app.run(host='0.0.0.0', port=5001, debug=False, threaded=True)