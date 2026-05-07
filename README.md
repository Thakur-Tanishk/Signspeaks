# SignSpeaks — Real-Time Sign Language Detection System

> Detects hand signs using a webcam, recognizes them with an LSTM model, and speaks the word aloud through an ESP32-powered speaker — all in real time.

---

## Project Description

SignSpeaks is a computer vision + deep learning project that bridges the gap between sign language and spoken communication. A user performs a hand sign in front of a webcam. The system detects the sign using MediaPipe landmarks, classifies it using a trained LSTM neural network, and outputs the spoken word through a physical speaker connected to an ESP32 microcontroller over WiFi.

The project is built as a college Major Project targeting the intersection of IoT, AI, and accessibility technology.

---

## Architecture Overview

```
Webcam
  ↓
MediaPipe (Hand + Pose Landmarks)
  ↓
LSTM Model (sign_model.h5)
  ↓
Flask TTS Server (tts_server.py)  ←→  test.py (detection loop)
  ↓
ESP32 (polls /latest every 500ms)
  ↓
MAX98357A Amplifier
  ↓
Speaker (speaks the detected word)
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10 |
| Computer Vision | MediaPipe 0.10.7 (Tasks API) |
| Deep Learning | TensorFlow / Keras (LSTM) |
| Backend Server | Flask |
| Text-to-Speech | gTTS (Google Text-to-Speech) |
| Microcontroller | ESP32 NodeMCU |
| Audio Amplifier | MAX98357A (I2S) |
| Arduino Library | ESP32-audioI2S by schreibfaul1 |
| Environment | Conda (Python 3.10) + VSCode |

---

## Project Structure

```
Major Project/
│
├── config.py              # All constants (actions, paths, hyperparameters)
├── utils.py               # MediaPipe setup, detection, keypoint extraction
├── Collect_webcam.py      # Data collection script (webcam-based)
├── train.py               # LSTM model training script
├── test.py                # Real-time inference (main detection loop)
├── tts_server.py          # Flask server (TTS + audio serving + ESP32 API)
│
├── MP_Data/               # Collected keypoint data (.npy files)
│   ├── hello/
│   │   ├── 0/  (sequence 0)
│   │   │   ├── 0.npy ... 29.npy
│   │   └── ...
│   └── thankyou/
│
├── models/
│   ├── sign_model.h5      # Trained LSTM model
│   └── training_plot.png  # Accuracy/Loss curves
│
├── audio_cache/           # Auto-generated MP3 files (gTTS output)
│   ├── hello.mp3
│   └── thankyou.mp3
│
├── hand_landmarker.task   # MediaPipe hand model (auto-downloaded)
├── pose_landmarker.task   # MediaPipe pose model (auto-downloaded)
│
└── sign_speaker/
    └── sign_speaker.ino   # Arduino code for ESP32
```

---

## Signs Supported

| Sign | Label |
|------|-------|
| Hello | `hello` |
| Thank You | `thankyou` |

> More signs can be added by updating `ACTIONS` in `config.py` and re-collecting data.

---

## Model Details

| Parameter | Value |
|-----------|-------|
| Architecture | 3-layer LSTM + 2 Dense layers |
| Input Shape | (30 frames, 258 features) |
| Features | Pose (132) + Left Hand (63) + Right Hand (63) |
| Output | Softmax over N classes |
| Optimizer | Adam (lr=0.001) |
| Loss | Categorical Crossentropy |
| Epochs | 500 (EarlyStopping patience=30) |
| Batch Size | 32 |
| Dropout | 0.3 after every LSTM layer |
| Sequences per Sign | 60 |
| Frames per Sequence | 30 |

---

## Hardware Setup

### Components Required

- ESP32 NodeMCU board
- MAX98357A I2S Audio Amplifier
- Small 4Ω / 8Ω Speaker
- Jumper wires
- USB cable (for ESP32 flashing)

### Wiring — MAX98357A → ESP32

```
MAX98357A Pin   →   ESP32 GPIO
──────────────────────────────
LRC             →   GPIO 25
BCLK            →   GPIO 26
DIN             →   GPIO 22
GND             →   GND
VIN             →   5V (USB rail)
Speaker +       →   MAX98357A "+" terminal
Speaker -       →   MAX98357A "-" terminal
```

---

## Installation & Setup

### Step 1 — Clone / Download Project

```bash
cd Desktop/VSCode
# Place all project files in "Major Project" folder
```

### Step 2 — Create Conda Environment

```bash
conda create -n signspeak python=3.10 -y
conda activate signspeak
```

### Step 3 — Install Dependencies

```bash
pip install tensorflow mediapipe==0.10.7 opencv-python numpy scikit-learn flask gtts requests
```

### Step 4 — Collect Training Data

```bash
python Collect_webcam.py
```

Perform each sign 60 times in front of webcam. Press SPACE to start each sequence.

### Step 5 — Train Model

```bash
python train.py
```

Model saved to `models/sign_model.h5`.

### Step 6 — Flash ESP32

1. Open `sign_speaker/sign_speaker.ino` in Arduino IDE
2. Fill in WiFi credentials and PC IP address
3. Install `ESP32-audioI2S` library (by schreibfaul1)
4. Flash to ESP32

---

## Running the Project

### Every Session — This Order Only:

```
Step 1: Run tts_server.py  (Terminal 1)
Step 2: Run test.py        (Terminal 2)
Step 3: Power on ESP32
Step 4: Perform sign in front of webcam
```

### Terminal 1 — TTS Server

```bash
python tts_server.py
```

Expected:
```
TTS Server → http://localhost:5000
* Running on http://0.0.0.0:5000
```

### Terminal 2 — Detection

```bash
python test.py
```

Expected:
```
MediaPipe loaded successfully.
Model loaded!
Webcam running... Press Q to quit.
```

---

## How It Works — Step by Step

1. **Webcam** captures live video frames
2. **MediaPipe** extracts 258 keypoints per frame (33 pose + 21 left hand + 21 right hand landmarks)
3. **30 frames** are buffered into a sequence
4. **LSTM model** predicts the sign with a confidence score
5. If confidence ≥ 85% and same sign detected for 10 consecutive frames → sign confirmed
6. **trigger_audio()** sends the word to `tts_server.py` via HTTP POST (background thread — zero FPS impact)
7. **tts_server** generates MP3 using Google TTS (cached after first generation)
8. **ESP32** polls `/latest` every 500ms → downloads MP3 from `/audio/<word>.mp3` → streams via I2S to MAX98357A → speaker outputs the word

---

## API Endpoints (tts_server.py)

| Method | Route | Description |
|--------|-------|-------------|
| POST | `/speak` | Receives detected word, generates MP3 |
| GET | `/latest` | Returns latest detected word (polled by ESP32) |
| GET | `/audio/<word>.mp3` | Serves the MP3 file to ESP32 |

---

## Configuration (config.py)

```python
ACTIONS           = ['hello', 'thankyou']   # Signs to detect
NUM_SEQUENCES     = 60                       # Sequences per sign
SEQUENCE_LENGTH   = 30                       # Frames per sequence
INPUT_FEATURES    = 258                      # Keypoints per frame
CONFIDENCE_THRESHOLD = 0.85                  # Min confidence to confirm sign
CONSISTENCY_FRAMES   = 10                    # Frames in a row to confirm
COOLDOWN_SECONDS     = 3.0                   # Gap between audio triggers
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| MediaPipe import error | Use Python 3.10 conda env, not 3.13 |
| Model load error (Dense quantization) | Use same TF version as training env |
| test.py slow / 1 FPS | tts_server must run in background thread (already fixed) |
| ESP32 "Poll failed" | PC IP changed — re-run ipconfig, update .ino |
| No audio from speaker | Check GPIO 25/26/22 wiring, VIN must be 5V |
| Audio distorted | Lower volume: `audio.setVolume(10)`, use 5V not 3.3V |
| tts_server connection timeout | Start tts_server BEFORE test.py |

---

## Environment Notes

- **Python version:** 3.10.x (conda environment `signspeak`)
- **MediaPipe version:** 0.10.7 — uses new Tasks API (`mp.tasks`), NOT deprecated `mp.solutions`
- **TensorFlow:** Compatible with Python 3.10
- **OS:** Windows 10/11
- **IDE:** VSCode with conda interpreter selected

---

## Future Improvements

- [ ] Add more signs (29 classes planned)
- [ ] Browser-based UI (Flask app.py with live video stream)
- [ ] Sentence formation (word + word = sentence)
- [ ] Mobile app integration
- [ ] Offline TTS (remove gTTS dependency)
- [ ] Model quantization for faster inference

---

## Author

**Tanishk**
Final Year B.Tech — Computer Science Engineering
Major Project | Real-Time Sign Language Detection System

---

## License

This project is for educational purposes only.
