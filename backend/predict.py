# backend/predict.py
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from model import SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH

MODEL_PATH = "../models/har_model.h5"
CLASSES_PATH = "../models/classes.npy"

_model = None
_classes = None

def get_model():
    global _model, _classes
    if _model is None:
        _model = load_model(MODEL_PATH)
        _classes = np.load(CLASSES_PATH, allow_pickle=True)
    return _model, _classes

def predict_video(video_path: str) -> dict:
    model, classes = get_model()
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    duration = round(total / fps, 1)

    if total == 0:
        return {"error": "Could not read video"}

    indices = np.linspace(0, total - 1, SEQUENCE_LENGTH, dtype=int)
    frames_dict = {}
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx in indices:
            f = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT)) / 255.0
            frames_dict[idx] = f
        idx += 1
    cap.release()

    frames = [frames_dict[i] for i in indices if i in frames_dict]
    if len(frames) < SEQUENCE_LENGTH:
        return {"error": "Video too short for analysis"}

    seq = np.expand_dims(np.array(frames), axis=0)
    preds = model.predict(seq)[0]
    pred_idx = int(np.argmax(preds))
    confidence = float(preds[pred_idx])
    action = str(classes[pred_idx])

    return {
        "action": action,
        "confidence": round(confidence * 100, 1),
        "all_scores": {str(classes[i]): round(float(preds[i]) * 100, 1) for i in range(len(classes))},
        "frames_analyzed": SEQUENCE_LENGTH,
        "video_duration": duration,
        "risk_level": "HIGH" if action == "walking" and confidence > 0.85 else
                      "MEDIUM" if confidence < 0.75 else "NORMAL"
    }