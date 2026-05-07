# config.py — Single source of truth for all settings
# ════════════════════════════════════════════════════════
#  HOW THIS FILE WORKS:
#  Every other file imports from here. Change a value once
#  here and it changes everywhere automatically.
#  OLD CONFIG HAD DUPLICATE VARIABLES (the second definition
#  was silently overwriting the first — nothing was optimized).
#  This version has zero duplicates.
# ════════════════════════════════════════════════════════

import numpy as np
import os

# ── Signs the model detects ───────────────────────────────────────
# 'no_sign' = background class (hands at rest, not signing)
# This is CRITICAL — without it, the model force-picks hello/thankyou
# even when you're doing nothing, causing false positives.
ACTIONS = np.array([
    'hello',
    'thankyou',
    'no_sign'
])

# ── Data collection settings ──────────────────────────────────────
DATA_PATH       = 'MP_Data'     # folder where .npy keypoint files are saved
NUM_SEQUENCES   = 60            # sequences per sign (was 30 — doubled for accuracy)
                                # NOTE: no_sign needs the most variety.
                                # Collect: hands in lap, arms crossed, reaching,
                                # typing, doing nothing — mix it all up.
SEQUENCE_LENGTH = 30            # frames per sequence (30 frames @ ~30fps = 1 second)
INPUT_FEATURES  = 258           # pose(132) + left_hand(63) + right_hand(63), no face

# ── Training settings ─────────────────────────────────────────────
EPOCHS        = 500             # EarlyStopping will quit early — this is just a ceiling
BATCH_SIZE    = 32
LEARNING_RATE = 0.001
DROPOUT_RATE  = 0.3             # prevents overfitting in LSTM layers
PATIENCE      = 30              # stop training if val_loss doesn't improve for 30 epochs

# ── Real-time inference settings ──────────────────────────────────
# These are used by app.py (web) and test.py (webcam window)
CONFIDENCE_THRESHOLD = 0.80    # model must be ≥80% confident to count
                                # (was 0.85 in app.py — slightly relaxed for better recall)
CONSISTENCY_FRAMES   = 6       # same sign must appear 6 frames in a row (was 10)
                                # 6 frames @ ~15fps inference = ~0.4 seconds. Feels instant.
COOLDOWN_SECONDS     = 1.5     # seconds before same word can repeat (was 2.0 or 3.0)

# ── Paths ─────────────────────────────────────────────────────────
MODEL_DIR  = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'sign_model.h5')