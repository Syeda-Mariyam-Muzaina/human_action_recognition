# backend/main.py  —  Real-time webcam HAR  (debug edition)
import os, sys, time, base64, traceback
import cv2, numpy as np
from collections import deque
from flask import Flask, request, jsonify, send_from_directory

# ── Try flask-cors, fall back gracefully ──────────────────
try:
    from flask_cors import CORS
    HAS_CORS = True
except ImportError:
    HAS_CORS = False
    print("[WARN] flask-cors not installed — run: pip install flask-cors")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Paths ─────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, 'frontend')
MODEL_PATH   = os.path.join(BASE_DIR, 'models', 'har_model.h5')
CLASSES_PATH = os.path.join(BASE_DIR, 'models', 'classes.npy')

print("\n" + "="*56)
print("  VIGILANT SENTINEL AI — startup diagnostics")
print("="*56)
print(f"  BASE_DIR     : {BASE_DIR}")
print(f"  FRONTEND_DIR : {FRONTEND_DIR}  exists={os.path.exists(FRONTEND_DIR)}")
print(f"  MODEL_PATH   : {MODEL_PATH}  exists={os.path.exists(MODEL_PATH)}")
print(f"  CLASSES_PATH : {CLASSES_PATH}  exists={os.path.exists(CLASSES_PATH)}")
print("="*56 + "\n")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path='')
if HAS_CORS:
    CORS(app)

# ── Model ─────────────────────────────────────────────────
_model   = None
_classes = None
MODEL_READY = os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH)

def get_model():
    global _model, _classes
    if _model is None:
        print("[HAR] Loading model…")
        from tensorflow.keras.models import load_model as _lm
        _model   = _lm(MODEL_PATH)
        _classes = np.load(CLASSES_PATH, allow_pickle=True)
        print(f"[HAR] Model loaded OK — classes: {list(_classes)}")
        # warm-up pass so first real inference isn't slow
        dummy = np.zeros((1, SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, 3))
        _model.predict(dummy, verbose=0)
        print("[HAR] Warm-up pass done")
    return _model, _classes

# ── Config ────────────────────────────────────────────────
SEQUENCE_LENGTH = 20
IMAGE_HEIGHT    = 64
IMAGE_WIDTH     = 64

frame_buffers = {}   # session_id → deque
event_log     = []

# ── Routes ────────────────────────────────────────────────
@app.route('/')
def index():
    tmpl = os.path.join(FRONTEND_DIR, 'templates', 'index.html')
    if os.path.exists(tmpl):
        return send_from_directory(os.path.join(FRONTEND_DIR, 'templates'), 'index.html')
    return "<h2>index.html not found at: " + tmpl + "</h2>", 404

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory(os.path.join(FRONTEND_DIR, 'static'), filename)

# ── Health / diagnostics ──────────────────────────────────
@app.route('/health')
def health():
    classes = []
    if os.path.exists(CLASSES_PATH):
        classes = list(np.load(CLASSES_PATH, allow_pickle=True))
    return jsonify({
        'status':       'online',
        'model_ready':  MODEL_READY,
        'model_path':   MODEL_PATH,
        'model_exists': os.path.exists(MODEL_PATH),
        'classes':      classes,
        'sequence_len': SEQUENCE_LENGTH,
        'image_size':   f"{IMAGE_WIDTH}x{IMAGE_HEIGHT}"
    })

# ── Test endpoint — sends a dummy prediction ──────────────
@app.route('/test_predict')
def test_predict():
    """Call this in browser to verify the model works at all."""
    if not MODEL_READY:
        return jsonify({'error': 'Model files not found', 'model_path': MODEL_PATH})
    try:
        model, classes = get_model()
        dummy  = np.random.rand(1, SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, 3)
        preds  = model.predict(dummy, verbose=0)[0]
        idx    = int(np.argmax(preds))
        return jsonify({
            'ok':       True,
            'action':   str(classes[idx]),
            'all':      {str(classes[i]): round(float(preds[i])*100,1) for i in range(len(classes))},
            'message':  'Model is working correctly'
        })
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e), 'trace': traceback.format_exc()})

# ── Main frame endpoint ───────────────────────────────────
@app.route('/frame', methods=['POST'])
def receive_frame():
    if not MODEL_READY:
        return jsonify({'error': 'Model not ready — check /health'}), 503

    # ── Parse JSON body ───────────────────────────────────
    try:
        data = request.get_json(force=True, silent=True)
        if data is None:
            return jsonify({'error': 'No JSON body received'}), 400
    except Exception as e:
        return jsonify({'error': 'JSON parse error: ' + str(e)}), 400

    image_b64  = data.get('image', '')
    session_id = data.get('session_id', 'default')

    if not image_b64:
        return jsonify({'error': 'image field is empty'}), 400

    # ── Decode Base64 → numpy frame ───────────────────────
    try:
        # Strip data URL prefix if present
        if ',' in image_b64:
            image_b64 = image_b64.split(',', 1)[1]
        img_bytes = base64.b64decode(image_b64)
        nparr     = np.frombuffer(img_bytes, np.uint8)
        frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return jsonify({'error': 'cv2.imdecode returned None — bad image data'}), 400
        frame = cv2.resize(frame_bgr, (IMAGE_WIDTH, IMAGE_HEIGHT)).astype(np.float32) / 255.0
    except Exception as e:
        return jsonify({'error': 'Frame decode failed: ' + str(e)}), 400

    # ── Buffer ────────────────────────────────────────────
    if session_id not in frame_buffers:
        frame_buffers[session_id] = deque(maxlen=SEQUENCE_LENGTH)
    buf = frame_buffers[session_id]
    buf.append(frame)

    buffered = len(buf)
    if buffered < SEQUENCE_LENGTH:
        return jsonify({
            'status':   'buffering',
            'buffered': buffered,
            'required': SEQUENCE_LENGTH,
            'progress': round(buffered / SEQUENCE_LENGTH * 100)
        })

    # ── Inference ─────────────────────────────────────────
    try:
        model, classes = get_model()
        seq   = np.expand_dims(np.array(buf), axis=0)  # (1,20,64,64,3)
        preds = model.predict(seq, verbose=0)[0]
        idx   = int(np.argmax(preds))
        action= str(classes[idx])
        conf  = round(float(preds[idx]) * 100, 1)
        all_scores = {str(classes[i]): round(float(preds[i])*100,1) for i in range(len(classes))}

        risk = ('HIGH'   if conf > 88 and action == 'walking' else
                'MEDIUM' if conf < 65 else 'NORMAL')

        result = {
            'status':      'ok',
            'action':      action,
            'confidence':  conf,
            'all_scores':  all_scores,
            'risk_level':  risk,
            'timestamp':   time.strftime('%H:%M:%S'),
            'frames_used': SEQUENCE_LENGTH
        }

        print(f"[HAR] {result['timestamp']}  {action.upper():10s}  {conf:5.1f}%  {risk}")

        event_log.insert(0, {
            'time':   result['timestamp'],
            'action': action,
            'conf':   conf,
            'risk':   risk
        })
        if len(event_log) > 300:
            event_log.pop()

        # Slide window — drop oldest 10 so next prediction fires after 10 new frames
        for _ in range(SEQUENCE_LENGTH // 2):
            if buf:
                buf.popleft()

        return jsonify(result)

    except Exception as e:
        tb = traceback.format_exc()
        print("[ERR] Inference failed:\n" + tb)
        return jsonify({'error': str(e), 'trace': tb}), 500

# ── Reset session buffer ──────────────────────────────────
@app.route('/reset_session', methods=['POST'])
def reset_session():
    data = request.get_json(force=True, silent=True) or {}
    sid  = data.get('session_id', 'default')
    if sid in frame_buffers:
        del frame_buffers[sid]
    print(f"[HAR] Session reset: {sid}")
    return jsonify({'reset': True, 'session_id': sid})

@app.route('/events')
def get_events():
    return jsonify({'events': event_log[:100]})

# ── Entry point ───────────────────────────────────────────
if __name__ == '__main__':
    if not MODEL_READY:
        print("\n⚠  WARNING: model files not found!")
        print(f"   Expected: {MODEL_PATH}")
        print(f"   Run train.py first.\n")
    else:
        print(f"\n✓  Model ready — pre-loading now…")
        try:
            get_model()
        except Exception as e:
            print(f"[ERR] Could not load model: {e}")

    print(f"\n  Open: http://127.0.0.1:8000")
    print(f"  Test model: http://127.0.0.1:8000/test_predict")
    print(f"  Health:     http://127.0.0.1:8000/health\n")
    app.run(debug=False, port=8000, host='127.0.0.1', threaded=True)