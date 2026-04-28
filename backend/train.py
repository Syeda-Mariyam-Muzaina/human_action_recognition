# backend/train.py
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from model import build_model, SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH

DATASET_DIR = "../dataset"
MODEL_SAVE_PATH = "../models/har_model.h5"
CLASSES = ["sitting", "standing", "walking"]

def extract_frames(video_path):
    """Extract SEQUENCE_LENGTH evenly spaced frames from a video."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return None
    indices = np.linspace(0, total - 1, SEQUENCE_LENGTH, dtype=int)
    frame_idx = 0
    grabbed = {}
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in indices:
            frame = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
            frame = frame / 255.0
            grabbed[frame_idx] = frame
        frame_idx += 1
    cap.release()
    for i in indices:
        if i in grabbed:
            frames.append(grabbed[i])
    if len(frames) == SEQUENCE_LENGTH:
        return np.array(frames)
    return None

def load_dataset(split="train"):
    X, y = [], []
    split_dir = os.path.join(DATASET_DIR, split)
    for label in CLASSES:
        class_dir = os.path.join(split_dir, label)
        if not os.path.exists(class_dir):
            print(f"[WARNING] Missing: {class_dir}")
            continue
        for fname in os.listdir(class_dir):
            fpath = os.path.join(class_dir, fname)
            seq = extract_frames(fpath)
            if seq is not None:
                X.append(seq)
                y.append(label)
                print(f"  Loaded: {label}/{fname}")
    return np.array(X), np.array(y)

print("Loading training data...")
X_train, y_train = load_dataset("train")
print("Loading test data...")
X_test, y_test = load_dataset("test")

# Encode labels
le = LabelEncoder()
le.fit(CLASSES)
y_train_enc = to_categorical(le.transform(y_train), num_classes=3)
y_test_enc = to_categorical(le.transform(y_test), num_classes=3)

print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

# Build & Train
model = build_model()

os.makedirs("../models", exist_ok=True)
callbacks = [
    ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True, monitor='val_accuracy', verbose=1),
    EarlyStopping(patience=10, restore_best_weights=True),
    ReduceLROnPlateau(patience=5, factor=0.5, verbose=1)
]

history = model.fit(
    X_train, y_train_enc,
    validation_data=(X_test, y_test_enc),
    epochs=50,
    batch_size=8,
    callbacks=callbacks
)

# Evaluation
print("\n=== Evaluation ===")
y_pred = np.argmax(model.predict(X_test), axis=1)
y_true = le.transform(y_test)
print(classification_report(y_true, y_pred, target_names=CLASSES))

# Save label order
np.save("../models/classes.npy", le.classes_)
print(f"\nModel saved to {MODEL_SAVE_PATH}")