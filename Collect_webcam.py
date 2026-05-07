import cv2
import os
import sys
import numpy as np
import time

# ── Fix import path ──────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATA_PATH, NUM_SEQUENCES, SEQUENCE_LENGTH
from utils  import mediapipe_detection, extract_keypoints, draw_landmarks

# ── Signs to collect ─────────────────────────────────────────────
ACTUAL_ACTIONS = [
    'hello',
    'thank_you'
    'no_sign'
]

# ── Create folders ───────────────────────────────────────────────
for action in ACTUAL_ACTIONS:
    for sequence in range(NUM_SEQUENCES):
        os.makedirs(os.path.join(DATA_PATH, action, str(sequence)), exist_ok=True)

print("Starting webcam... Press Q anytime to quit.\n")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam not found!")
    sys.exit(1)

for action in ACTUAL_ACTIONS:
    print(f"\n{'='*50}")
    print(f"  NEXT SIGN: {action.upper()}")
    print(f"  You will perform this {NUM_SEQUENCES} times")
    print(f"{'='*50}\n")

    for sequence in range(NUM_SEQUENCES):

        # ── Wait screen — press SPACE to start each sequence ─────
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Black overlay
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (640, 150), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

            cv2.putText(frame,
                f'SIGN: {action.upper()}',
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
            cv2.putText(frame,
                f'Set {sequence + 1} of {NUM_SEQUENCES}  |  Press SPACE to start',
                (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            cv2.putText(frame,
                'Press Q to quit',
                (20, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 255), 1)

            cv2.imshow('SignSpeaks — Data Collection', frame)
            key = cv2.waitKey(10) & 0xFF

            if key == ord(' '):   # SPACE = start recording
                break
            if key == ord('q'):   # Q = quit
                cap.release()
                cv2.destroyAllWindows()
                print("\nQuit by user.")
                sys.exit(0)

        # ── 3 second countdown ───────────────────────────────────
        for countdown in [3, 2, 1]:
            ret, frame = cap.read()
            cv2.putText(frame,
                f'Starting in {countdown}...',
                (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            cv2.imshow('SignSpeaks — Data Collection', frame)
            cv2.waitKey(1000)

        # ── Record 30 frames ─────────────────────────────────────
        for frame_num in range(SEQUENCE_LENGTH):
            ret, frame = cap.read()
            if not ret:
                break

            # Run MediaPipe
            hand_result, pose_result = mediapipe_detection(frame)
            draw_landmarks(frame, hand_result, pose_result)
            keypoints = extract_keypoints(hand_result, pose_result)

            # Recording indicator
            cv2.circle(frame, (620, 20), 10, (0, 0, 255), -1)   # red dot
            cv2.putText(frame,
                f'REC  {action.upper()}  Frame {frame_num + 1}/{SEQUENCE_LENGTH}',
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            cv2.putText(frame,
                f'Set {sequence + 1} of {NUM_SEQUENCES}',
                (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow('SignSpeaks — Data Collection', frame)
            cv2.waitKey(1)

            # Save keypoints
            save_path = os.path.join(
                DATA_PATH, action, str(sequence), str(frame_num)
            )
            np.save(save_path, keypoints)

        print(f"  ✓ Saved: {action} — set {sequence + 1}/{NUM_SEQUENCES}")

cap.release()
cv2.destroyAllWindows()

print("\n" + "="*50)
print("  ALL DONE! Data collection complete.")
print(f"  Collected: {len(ACTUAL_ACTIONS) * NUM_SEQUENCES} sequences total")
print("  Next step: run train.py")
print("="*50)