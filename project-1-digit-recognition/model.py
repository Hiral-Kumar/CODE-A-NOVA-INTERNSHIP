from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam


def build_cnn():
    """
    Input  : (28, 28, 1) grayscale image
    Output : softmax probabilities over 10 digit classes
    Target accuracy: ~99% on MNIST test set
    """
    model = Sequential([

        # ── Block 1: edge & curve detection ──────────────
        Conv2D(32, (3, 3), activation="relu", padding="same",
               input_shape=(28, 28, 1)),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation="relu", padding="same"),
        MaxPooling2D((2, 2)),          # 28×28 → 14×14
        Dropout(0.25),

        # ── Block 2: complex pattern detection ───────────
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        MaxPooling2D((2, 2)),          # 14×14 → 7×7
        Dropout(0.25),

        # ── Classifier ───────────────────────────────────
        Flatten(),                     # 7×7×64 = 3136 features
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(10, activation="softmax")   # 10 digit classes
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


if __name__ == "__main__":
    m = build_cnn()
    m.summary()