import os
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)

from dataset import load_mnist, visualize_samples, plot_distribution
from preprocess import preprocess_data
from model import build_cnn

os.makedirs("plots", exist_ok=True)
os.makedirs("model", exist_ok=True)

# ── 1. Load ──────────────────────────────────────────────
print("\n[1/4] Loading MNIST...")
(X_train_raw, y_train_raw), (X_test_raw, y_test_raw) = load_mnist()
visualize_samples(X_train_raw, y_train_raw)
plot_distribution(y_train_raw)

# ── 2. Preprocess ────────────────────────────────────────
print("\n[2/4] Preprocessing...")
X_train, y_train, X_test, y_test = preprocess_data(
    X_train_raw, y_train_raw, X_test_raw, y_test_raw
)

# ── 3. Build ─────────────────────────────────────────────
print("\n[3/4] Building CNN...")
model = build_cnn()
model.summary()

# ── 4. Train ─────────────────────────────────────────────
print("\n[4/4] Training...")
callbacks = [
    EarlyStopping(
        monitor="val_loss", patience=5,
        restore_best_weights=True, verbose=1
    ),
    ModelCheckpoint(
        "model/digit_model.h5", save_best_only=True,
        monitor="val_accuracy", verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss", factor=0.5,
        patience=3, min_lr=1e-6, verbose=1
    )
]

history = model.fit(
    X_train, y_train,
    batch_size=128,
    epochs=25,
    validation_split=0.1,
    callbacks=callbacks,
    verbose=1
)

# ── Plot training history ────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history["accuracy"],     label="Train",      linewidth=2)
ax1.plot(history.history["val_accuracy"], label="Validation", linewidth=2)
ax1.set_title("Model Accuracy")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(history.history["loss"],     label="Train",      linewidth=2)
ax2.plot(history.history["val_loss"], label="Validation", linewidth=2)
ax2.set_title("Model Loss")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("plots/training_history.png", dpi=150, bbox_inches="tight")
print("Saved → plots/training_history.png")
plt.show()

# ── Final test evaluation ────────────────────────────────
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n{'='*40}")
print(f"  Test Accuracy : {test_acc * 100:.2f}%")
print(f"  Test Loss     : {test_loss:.4f}")
print(f"{'='*40}")