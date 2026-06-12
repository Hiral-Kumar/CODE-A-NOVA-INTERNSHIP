import numpy as np
from tensorflow.keras.utils import to_categorical


def preprocess_data(X_train, y_train, X_test, y_test):
    # Normalize pixel values: [0, 255] → [0.0, 1.0]
    X_train = X_train.astype("float32") / 255.0
    X_test  = X_test.astype("float32")  / 255.0

    # Add channel dimension for CNN: (N, 28, 28) → (N, 28, 28, 1)
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test  = X_test.reshape(-1, 28, 28, 1)

    # One-hot encode: 7 → [0,0,0,0,0,0,0,1,0,0]
    y_train_enc = to_categorical(y_train, num_classes=10)
    y_test_enc  = to_categorical(y_test,  num_classes=10)

    print(f"X_train: {X_train.shape}  y_train: {y_train_enc.shape}")
    print(f"X_test : {X_test.shape}   y_test : {y_test_enc.shape}")

    return X_train, y_train_enc, X_test, y_test_enc


def preprocess_single_image(img_array):
    """
    For inference: accepts a (28,28) or (28,28,1) numpy array
    with pixel values in [0,255]. Returns (1, 28, 28, 1) normalized tensor.
    """
    img = img_array.astype("float32")
    if img.ndim == 2:
        img = img.reshape(28, 28, 1)
    img = img / 255.0
    return np.expand_dims(img, axis=0)