# tts_server.py
# Run this BEFORE test.py, every session

from flask import Flask, request, jsonify, send_file
from gtts import gTTS
import os

app = Flask(__name__)

AUDIO_FOLDER = "audio_cache"
os.makedirs(AUDIO_FOLDER, exist_ok=True)

# This variable stores the latest detected word
# ESP32 polls /latest to read it
current_word = ""

# ── Route 1: test.py posts detected word here ────────────────────
@app.route("/speak", methods=["POST"])
def speak():
    global current_word

    data = request.get_json()
    word = data.get("word", "").strip().lower()

    if not word:
        return jsonify({"error": "no word"}), 400

    mp3_path = os.path.join(AUDIO_FOLDER, f"{word}.mp3")

    # Generate MP3 only if not already cached
    if not os.path.exists(mp3_path):
        print(f"[TTS] Generating: {word}")
        tts = gTTS(text=word, lang="en")
        tts.save(mp3_path)
    else:
        print(f"[TTS] Cached:     {word}")

    current_word = word
    return jsonify({"status": "ok", "word": word})


# ── Route 2: ESP32 polls this every 500ms ────────────────────────
@app.route("/latest", methods=["GET"])
def latest():
    return current_word   # plain text like: hello


# ── Route 3: ESP32 downloads the MP3 from here ───────────────────
@app.route("/audio/<word>.mp3", methods=["GET"])
def serve_audio(word):
    mp3_path = os.path.join(AUDIO_FOLDER, f"{word}.mp3")
    if not os.path.exists(mp3_path):
        return "not found", 404
    return send_file(mp3_path, mimetype="audio/mpeg")


if __name__ == "__main__":
    print("=" * 45)
    print("  TTS Server  →  http://localhost:5000")
    print("  Find your WiFi IP: run  ipconfig")
    print("  (ESP32 uses that IP, not localhost)")
    print("=" * 45)
    app.run(host="0.0.0.0", port=5000, debug=False)

    ##& "C:\Users\Administrator\Desktop\VsCode\Major Project\.venv\Scripts\python.exe" "c:/Users/Administrator/Desktop/VsCode/Major Project/test.py"