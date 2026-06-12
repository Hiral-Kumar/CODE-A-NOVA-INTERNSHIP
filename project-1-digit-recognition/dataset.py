import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.datasets import mnist


def load_mnist():
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    print(f"Train : {X_train.shape} | Labels: {y_train.shape}")
    print(f"Test  : {X_test.shape}  | Labels: {y_test.shape}")
    print(f"Pixel range : [{X_train.min()}, {X_train.max()}]")
    print(f"Classes     : {np.unique(y_train)}")
    return (X_train, y_train), (X_test, y_test)


def visualize_samples(X, y, save_path="plots/sample_digits.png"):
    os.makedirs("plots", exist_ok=True)
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle("Sample MNIST Digits (one per class)", fontsize=14, fontweight="bold")
    indices = [np.where(y == i)[0][0] for i in range(10)]
    for i, ax in enumerate(axes.flat):
        ax.imshow(X[indices[i]], cmap="gray")
        ax.set_title(f"Digit: {i}", fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()


def plot_distribution(y_train, save_path="plots/class_distribution.png"):
    os.makedirs("plots", exist_ok=True)
    plt.figure(figsize=(9, 4))
    counts = np.bincount(y_train)
    bars = plt.bar(range(10), counts, color=sns.color_palette("viridis", 10))
    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 80,
            str(count), ha="center", va="bottom", fontsize=9
        )
    plt.title("Training Set — Class Distribution", fontsize=13)
    plt.xlabel("Digit Class")
    plt.ylabel("Sample Count")
    plt.xticks(range(10))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()


if __name__ == "__main__":
    (X_train, y_train), (X_test, y_test) = load_mnist()
    visualize_samples(X_train, y_train)
    plot_distribution(y_train)