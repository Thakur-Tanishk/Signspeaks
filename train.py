# train.py — SignSpeaks Model Training (Accuracy Edition)
# ════════════════════════════════════════════════════════
#  WHAT CHANGED FROM OLD VERSION:
#  1. Added L2 regularization to Dense layers → less overfitting
#  2. Added BatchNormalization → faster, more stable training
#  3. Better model architecture (64 units → less underfitting)
#  4. Stricter train/val split (20% val instead of 15%)
#  5. Better confusion matrix output so you can see per-sign accuracy
#
#  OVERFITTING FIX (v2):
#  6. Added recurrent_dropout=0.2 to BOTH LSTM layers
#     → regularizes the hidden→hidden connections (the actual memory),
#       which is where LSTM overfitting lives. Normal Dropout only
#       covers input/output, not the recurrent step.
#  7. Increased L2 on Dense layers: 1e-4 → 3e-4
#  8. Increased final Dropout: 0.25 → 0.3
# ════════════════════════════════════════════════════════

import os
import sys
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.regularizers import l2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    ACTIONS, DATA_PATH, NUM_SEQUENCES, SEQUENCE_LENGTH,
    INPUT_FEATURES, EPOCHS, BATCH_SIZE, LEARNING_RATE,
    DROPOUT_RATE, PATIENCE, MODEL_DIR, MODEL_PATH
)

# ── Step 1: Load keypoint data ────────────────────────────────────
print("=" * 52)
print("  SignSpeaks — Training")
print("=" * 52)
print(f"\nSigns    : {list(ACTIONS)}")
print(f"Sequences: {NUM_SEQUENCES} per sign")
print(f"Frames   : {SEQUENCE_LENGTH} per sequence")
print(f"Features : {INPUT_FEATURES} per frame\n")
print("Loading data from MP_Data ...")

sequences = []
labels    = []
label_map = {action: idx for idx, action in enumerate(ACTIONS)}
missing   = 0

for action in ACTIONS:
    loaded_for_action = 0
    for seq in range(NUM_SEQUENCES):
        window = []
        valid  = True

        for frame in range(SEQUENCE_LENGTH):
            path = os.path.join(DATA_PATH, action, str(seq), f"{frame}.npy")
            if not os.path.exists(path):
                missing += 1
                valid = False
                break
            window.append(np.load(path))

        if valid:
            sequences.append(window)
            labels.append(label_map[action])
            loaded_for_action += 1

    print(f"  {action:<12}: {loaded_for_action} sequences loaded")

print(f"\n  Total loaded : {len(sequences)} sequences")
print(f"  Missing files: {missing}")

if len(sequences) == 0:
    print("\nERROR: No data found. Run collect_webcam.py first.")
    sys.exit(1)

# Check for class imbalance
print("\nClass distribution:")
for action, idx in label_map.items():
    count = labels.count(idx)
    bar   = "█" * int(count / max(labels.count(i) for i in label_map.values()) * 20)
    print(f"  {action:<12}: {count:3d}  {bar}")

# ── Step 2: Prepare arrays ────────────────────────────────────────
X = np.array(sequences)                         # (N, 30, 258)
y = to_categorical(labels, num_classes=len(ACTIONS))

print(f"\nX shape: {X.shape}")
print(f"y shape: {y.shape}")

# ── Step 3: Train / validation split ─────────────────────────────
# 20% validation (was 15%) — more reliable accuracy estimate
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y       # ensures each class is equally represented in both splits
)
print(f"\nTrain: {len(X_train)} samples")
print(f"Val  : {len(X_val)}   samples")

# ── Step 4: Build LSTM model ──────────────────────────────────────
# Architecture notes:
#   - LSTM layers learn TEMPORAL patterns (how the sign moves over time)
#   - recurrent_dropout regularizes the hidden→hidden connections inside
#     the LSTM cell — this is where temporal memorisation happens and
#     where overfitting in sequence models mostly comes from
#   - Dropout prevents overfitting on outputs (randomly disables 30% of neurons)
#   - BatchNormalization normalizes activations → faster, more stable convergence
#   - L2 regularization on Dense layers → penalizes large weights → less overfitting
#   - Softmax output: turns raw scores into probabilities that sum to 1.0
print("\nBuilding model ...")

model = Sequential([
    # ── LSTM Block 1 ──────────────────────────────────────────────
    # recurrent_dropout=0.2: at each timestep, randomly zeroes 20% of the
    # gates that connect hidden_t-1 → hidden_t. This forces the model to
    # not rely too heavily on any single memory path across time steps.
    # kernel_regularizer: penalises large input→hidden weights too.
    LSTM(64, return_sequences=True,
         input_shape=(SEQUENCE_LENGTH, INPUT_FEATURES),
         recurrent_dropout=0.2,
         kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    Dropout(DROPOUT_RATE),

    # ── LSTM Block 2 ──────────────────────────────────────────────
    LSTM(64, return_sequences=False,
         recurrent_dropout=0.2,
         kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    Dropout(DROPOUT_RATE),

    # ── Dense classifier ──────────────────────────────────────────
    # L2 bumped 1e-4 → 3e-4: the old model hit 100% train accuracy,
    # meaning it was memorising. Stronger penalty pushes train acc
    # down slightly, which closes the train/val gap.
    Dense(64, activation='relu', kernel_regularizer=l2(3e-4)),
    Dropout(0.3),                    # was 0.25

    Dense(32, activation='relu', kernel_regularizer=l2(3e-4)),

    Dense(len(ACTIONS), activation='softmax')
], name='SignSpeaks_LSTM')

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ── Step 5: Callbacks ─────────────────────────────────────────────
# These run automatically after each epoch
os.makedirs(MODEL_DIR, exist_ok=True)

callbacks = [
    # Stop training when val_loss stops improving
    EarlyStopping(
        monitor='val_loss',
        patience=PATIENCE,           # wait 30 epochs before stopping
        restore_best_weights=True,   # go back to the best epoch's weights
        verbose=1
    ),
    # Save the best model to disk automatically
    ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    # Reduce learning rate when training stalls
    # Example: LR goes 0.001 → 0.0005 → 0.00025 as training plateaus
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=1e-6,
        verbose=1
    )
]

# ── Step 6: Train ─────────────────────────────────────────────────
print("\nTraining started ... (EarlyStopping will stop it automatically)\n")

history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    verbose=1
)

# ── Step 7: Evaluate ──────────────────────────────────────────────
print("\n" + "=" * 52)
print("  EVALUATION RESULTS")
print("=" * 52)

val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
print(f"\nVal Loss    : {val_loss:.4f}")
print(f"Val Accuracy: {val_acc * 100:.2f}%")

y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
y_true = np.argmax(y_val, axis=1)

print("\nPer-Sign Accuracy:")
print(classification_report(y_true, y_pred, target_names=list(ACTIONS)))

print("Confusion Matrix (rows=actual, cols=predicted):")
cm = confusion_matrix(y_true, y_pred)
header = f"{'':12}" + "  ".join(f"{a[:8]:8}" for a in ACTIONS)
print(header)
for i, row in enumerate(cm):
    print(f"{ACTIONS[i]:<12}  " + "  ".join(f"{v:8d}" for v in row))

# ── Step 8: Overfitting check ─────────────────────────────────────
final_train_acc = history.history['accuracy'][-1]
final_val_acc   = history.history['val_accuracy'][-1]
gap             = final_train_acc - final_val_acc

print(f"\nOverfitting check:")
print(f"  Train acc : {final_train_acc*100:.1f}%")
print(f"  Val acc   : {final_val_acc*100:.1f}%")
print(f"  Gap       : {gap*100:.1f}%  ", end="")
if gap < 0.05:
    print("✅  No overfitting — excellent!")
elif gap < 0.10:
    print("⚠️   Mild overfitting — acceptable")
else:
    print("🚨  Overfitting detected! Collect more data or increase dropout.")

# ── Step 9: Training plots ────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('SignSpeaks Training Results', fontsize=14)

axes[0].plot(history.history['accuracy'],     label='Train', color='#2196F3')
axes[0].plot(history.history['val_accuracy'], label='Val',   color='#4CAF50')
axes[0].axhline(y=0.85, color='red', linestyle='--', alpha=0.5, label='85% target')
axes[0].set_title('Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(history.history['loss'],     label='Train', color='#2196F3')
axes[1].plot(history.history['val_loss'], label='Val',   color='#4CAF50')
axes[1].set_title('Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(MODEL_DIR, 'training_plot.png')
plt.savefig(plot_path, dpi=120)
plt.close()

# ── Done ──────────────────────────────────────────────────────────
print(f"\nModel saved   → {MODEL_PATH}")
print(f"Training plot → {plot_path}")
print("\nNext step: python app.py")