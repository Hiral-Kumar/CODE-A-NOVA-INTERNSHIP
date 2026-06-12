import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model

from dataset import load_mnist
from preprocess import preprocess_data

os.makedirs("plots", exist_ok=True)

# ── Load ─────────────────────────────────────────────────
model = load_model("model/digit_model.h5")
print("Model loaded.")

(X_train_raw, y_train_raw), (X_test_raw, y_test_raw) = load_mnist()
X_train, y_train, X_test, y_test = preprocess_data(
    X_train_raw, y_train_raw, X_test_raw, y_test_raw
)

# ── Predict ──────────────────────────────────────────────
y_prob  = model.predict(X_test, verbose=0)
y_pred  = np.argmax(y_prob, axis=1)
y_true  = y_test_raw

# ── Classification Report ────────────────────────────────
print("\nClassification Report:")
print(classification_report(
    y_true, y_pred,
    target_names=[str(i) for i in range(10)]
))

# ── Confusion Matrix ─────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=range(10), yticklabels=range(10),
    linewidths=0.5
)
plt.title("Confusion Matrix — MNIST CNN", fontsize=14)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Saved → plots/confusion_matrix.png")
plt.show()

# ── Wrong Predictions Grid ───────────────────────────────
wrong_idx = np.where(y_pred != y_true)[0]
print(f"\nWrong predictions: {len(wrong_idx)} / {len(y_true)} "
      f"({len(wrong_idx)/len(y_true)*100:.2f}%)")

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
fig.suptitle("Sample Wrong Predictions", fontsize=13)
for i, ax in enumerate(axes.flat):
    if i < len(wrong_idx):
        idx = wrong_idx[i]
        ax.imshow(X_test[idx].squeeze(), cmap="gray")
        conf = y_prob[idx][y_pred[idx]] * 100
        ax.set_title(
            f"True:{y_true[idx]}  Pred:{y_pred[idx]}\n{conf:.1f}% conf",
            fontsize=8
        )
        ax.axis("off")
plt.tight_layout()
plt.savefig("plots/wrong_predictions.png", dpi=150, bbox_inches="tight")
print("Saved → plots/wrong_predictions.png")
plt.show()