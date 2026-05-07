import cv2
import numpy as np
import mediapipe as mp
import urllib.request
import os
import time

# ── Step 1: Download model files (only once, auto-skips if already downloaded) ──
HAND_MODEL = 'hand_landmarker.task'
POSE_MODEL = 'pose_landmarker.task'

if not os.path.exists(HAND_MODEL):
    print("Downloading hand model... (one time only)")
    urllib.request.urlretrieve(
        'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task',
        HAND_MODEL
    )
    print("Hand model downloaded.")

if not os.path.exists(POSE_MODEL):
    print("Downloading pose model... (one time only)")
    urllib.request.urlretrieve(
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',
        POSE_MODEL
    )
    print("Pose model downloaded.")

# ── Step 2: Setup new mediapipe Tasks API ────────────────────────
BaseOptions          = mp.tasks.BaseOptions
HandLandmarker       = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions= mp.tasks.vision.HandLandmarkerOptions
PoseLandmarker       = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions= mp.tasks.vision.PoseLandmarkerOptions
RunningMode          = mp.tasks.vision.RunningMode

# Create hand detector (VIDEO mode for webcam)
hand_landmarker = HandLandmarker.create_from_options(
    HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=RunningMode.IMAGE,   # ✅
        num_hands=2
    )
)

# Create pose detector (VIDEO mode for webcam)
pose_landmarker = PoseLandmarker.create_from_options(
    PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=RunningMode.IMAGE
    )
)

print("MediaPipe loaded successfully.")

# ── Step 3: Detection function ───────────────────────────────────
def mediapipe_detection(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hand_result = hand_landmarker.detect(mp_image)    # ✅ no timestamp needed
    pose_result = pose_landmarker.detect(mp_image)    # ✅
    return hand_result, pose_result

# ── Step 4: Extract keypoints ────────────────────────────────────
def extract_keypoints(hand_result, pose_result):
    # Pose — 33 landmarks x 4 values = 132
    if pose_result.pose_landmarks:
        pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                         for lm in pose_result.pose_landmarks[0]]).flatten()
    else:
        pose = np.zeros(33 * 4)

    # Hands — left and right, 21 landmarks x 3 = 63 each
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)

    if hand_result.hand_landmarks and hand_result.handedness:
        for landmarks, handedness in zip(hand_result.hand_landmarks,
                                         hand_result.handedness):
            label  = handedness[0].display_name
            coords = np.array([[lm.x, lm.y, lm.z]
                                for lm in landmarks]).flatten()
            if label == 'Left':
                lh = coords
            else:
                rh = coords

    return np.concatenate([pose, lh, rh])  # 258 features total

# ── Step 5: Draw landmarks on screen ────────────────────────────
def draw_landmarks(image, hand_result, pose_result):
    h, w, _ = image.shape

    # Draw pose
    if pose_result.pose_landmarks:
        for lm in pose_result.pose_landmarks[0]:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(image, (cx, cy), 3, (80, 44, 121), -1)

    # Draw hands
    if hand_result.hand_landmarks:
        for landmarks in hand_result.hand_landmarks:
            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(image, (cx, cy), 5, (245, 117, 66), -1)


# ── Quick test (only runs when you run utils.py directly) ────────
if __name__ == "__main__":
    # Webcam needs VIDEO mode — reinitialize for live testing
    hand_landmarker_video = HandLandmarker.create_from_options(
        HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_MODEL),
            running_mode=RunningMode.VIDEO,
            num_hands=2
        )
    )
    pose_landmarker_video = PoseLandmarker.create_from_options(
        PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=POSE_MODEL),
            running_mode=RunningMode.VIDEO
        )
    )
    print("Testing webcam... Press Q to quit.")
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(time.time() * 1000)
        hand_result = hand_landmarker_video.detect_for_video(mp_image, ts)
        pose_result = pose_landmarker_video.detect_for_video(mp_image, ts)
        draw_landmarks(frame, hand_result, pose_result)
        keypoints = extract_keypoints(hand_result, pose_result)
        cv2.putText(frame, f'Keypoints shape: {keypoints.shape}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('SignSpeaks - utils test', frame)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()