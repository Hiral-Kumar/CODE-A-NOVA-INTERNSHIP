# Project 1(b) — Handwritten Digit Recognition

A CNN-based computer vision project that identifies handwritten digits (0–9)
from image data. Trained on the MNIST dataset with ~99% test accuracy.
Includes an interactive Streamlit web app to draw or upload digits for live prediction.

## Tech Stack
- Python 3.10+
- TensorFlow / Keras (CNN model)
- NumPy, Matplotlib, Seaborn
- Scikit-learn (evaluation metrics)
- Streamlit + streamlit-drawable-canvas (web app)
- Pillow (image processing)

## Project Structure
project-1-digit-recognition/
├── dataset.py        # Load + visualize MNIST
├── preprocess.py     # Normalize, reshape, one-hot encode
├── model.py          # CNN architecture definition
├── train.py          # Full training pipeline
├── evaluate.py       # Confusion matrix + wrong predictions
├── app.py            # Streamlit web app
├── model/            # Saved model (auto-created after training)
├── plots/            # Generated charts (auto-created)
└── requirements.txt