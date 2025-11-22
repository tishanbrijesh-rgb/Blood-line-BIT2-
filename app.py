# Improved app.py — Flask server with /video_feed, /metrics, /capture and control endpoints.
# Save this as app.py (overwrite existing), then run: python app.py
import os
from werkzeug.utils import secure_filename
from flask import send_file
import numpy as np
import time
import threading
from flask import Flask, Response, jsonify, render_template, request
import cv2


# Try to import your local modules. Adjust if your folders are named differently.
try:
    import capture as capture_mod
    import landmarks as landmarks_mod
    import metrics as metrics_mod
    import decision as decision_mod
except Exception:
    # fallback for alternate folder names (some repo copies use "caputre" or "landmark")
    try:
        from caputre import capture as capture_mod
        from landmark import landmarks as landmarks_mod
        from metrics import metrics as metrics_mod
        from decision import decision as decision_mod
    except Exception as e:
        print("[app.py] Failed to import project modules:", e)
        raise

app = Flask(__name__, template_folder="templates")

# Shared state
state = {
    "frame_bytes": None,
    "metrics": {},
    "label": "NO FACE",
    "confidence": None,
    "running": True,
    "paused": False,
    "overlay": True,
    "camera_source": 0,
    "logs": []
}
state_lock = threading.Lock()

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with state_lock:
        state["logs"].append(f"[{ts}] {msg}")
        if len(state["logs"]) > 2000:
            state["logs"] = state["logs"][-2000:]

def processing_loop(source=0, width=640, height=480, sleep_interval=0.01):
    """Background processing loop: capture, run landmarks -> metrics -> decision, keep latest frame."""
    try:
        cap = capture_mod.VideoCapture(source=source, width=width, height=height)
    except Exception as e:
        log(f"Failed to open camera {source}: {e}")
        return

    extractor = landmarks_mod.LandmarkExtractor()
    metrics_calc = metrics_mod.MetricsCalculator()
    decision_engine = decision_mod.DecisionEngine(history_size=90)

    frame_count = 0
    try:
        for frame in cap.frame_generator():
            with state_lock:
                if not state.get("running", True):
                    break
                paused = state.get("paused", False)
                overlay_on = state.get("overlay", True)

            if paused:
                time.sleep(0.05)
                continue

            frame_count += 1
            landmarks = extractor.extract_landmarks(frame)
            if landmarks is not None:
                annotated = extractor.draw_landmarks(frame, landmarks)
                metrics = metrics_calc.calculate_metrics(landmarks, annotated)
                decision = decision_engine.analyze_metrics(metrics)
                label = decision.get("label", "REAL")
            else:
                annotated = frame
                metrics = {}
                decision = {"label": "NO FACE", "raw_score": 0}
                label = "NO FACE"

            if overlay_on:
                try:
                    overlay = annotated.copy()
                    h, w = overlay.shape[:2]
                    cv2.rectangle(overlay, (8,8),(340,92),(18,18,18), -1)
                    cv2.putText(overlay, f"STATUS: {label}", (18,40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                    cv2.putText(overlay, f"Frames: {frame_count}", (18,66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
                except Exception:
                    overlay = annotated
            else:
                overlay = annotated

            ret, buf = cv2.imencode(".jpg", overlay)
            if not ret:
                continue
            jbytes = buf.tobytes()

            with state_lock:
                state["frame_bytes"] = jbytes
                state["metrics"] = metrics or {}
                state["label"] = label

            time.sleep(sleep_interval)
    except Exception as e:
        log(f"Processing loop exception: {e}")
    finally:
        try:
            cap.release()
        except Exception:
            pass
        log("Processing loop exited")

# Start background thread
bg_thread = threading.Thread(target=processing_loop, kwargs={"source": state["camera_source"]}, daemon=True)
bg_thread.start()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    def generator():
        while True:
            with state_lock:
                frame = state.get("frame_bytes")
            if frame is None:
                time.sleep(0.05)
                continue
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.03)
    return Response(generator(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/metrics")
def metrics():
    with state_lock:
        payload = {
            "label": state.get("label"),
            "metrics": state.get("metrics", {}),
            "confidence": state.get("confidence")
        }
    return jsonify(payload)

@app.route("/capture")
def capture_route():
    with state_lock:
        frame = state.get("frame_bytes")
    if not frame:
        return jsonify({"error":"no_frame"}), 404
    return Response(frame, mimetype="image/jpeg")

@app.route("/start", methods=["POST"])
def start_route():
    with state_lock:
        state["paused"] = False
        state["running"] = True
    log("Start requested")
    return jsonify({"status":"started"})

@app.route("/pause", methods=["POST"])
def pause_route():
    with state_lock:
        state["paused"] = True
    log("Paused via API")
    return jsonify({"status":"paused"})

@app.route("/stop", methods=["POST"])
def stop_route():
    with state_lock:
        state["paused"] = True
        state["running"] = False
    log("Stopped via API")
    return jsonify({"status":"stopped"})

@app.route("/toggle_overlay", methods=["POST"])
def toggle_overlay():
    with state_lock:
        state["overlay"] = not state.get("overlay", True)
    log(f"Overlay toggled -> {state['overlay']}")
    return jsonify({"overlay": state["overlay"]})

@app.route("/set_camera", methods=["POST"])
def set_camera():
    data = request.get_json() or {}
    src = data.get("source")
    try:
        src = int(src)
    except Exception:
        return jsonify({"error":"invalid_source"}), 400
    with state_lock:
        state["camera_source"] = src
    log(f"Camera set to {src} (restart required)")
    return jsonify({"status":"ok", "camera_source": src})

@app.route("/logs")
def logs_route():
    with state_lock:
        logs_copy = list(state.get("logs", []))
    return jsonify({"logs": logs_copy})

if __name__ == "__main__":
    # Run on all addresses (0.0.0.0) and port 5000
    app.run(host="0.0.0.0", port=5000, threaded=True)
# ========== Model & Video Upload + Inference ==========

# Directory to store uploaded models & videos
UPLOAD_DIR = os.path.join(os.getcwd(), "uploads")
MODEL_DIR  = os.path.join(UPLOAD_DIR, "models")
VIDEO_DIR  = os.path.join(UPLOAD_DIR, "videos")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)

# Global state for currently loaded model
loaded_model = {
    "path": None,
    "type": None,   # "tflite", "tf", "torch"
    "obj": None,    # loaded model object
    "meta": {}      # optional metadata (input_shape, labels, notes)
}

ALLOWED_MODEL_EXT = {".tflite", ".pb", ".pt", ".pth"}  # adjust
ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

def allowed_file(filename, allowed_exts):
    _, ext = os.path.splitext(filename.lower())
    return ext in allowed_exts

# --- Model loading helpers ---
def load_tflite_model(path):
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    details = interpreter.get_input_details()
    return ("tflite", interpreter, details)

def load_tensorflow_model(path):
    import tensorflow as tf
    model = tf.keras.models.load_model(path)
    return ("tf", model, model.input_shape)

def load_torch_model(path, device="cpu"):
    import torch
    model = torch.load(path, map_location=device)
    model.eval()
    return ("torch", model, None)

def load_model_for_path(path):
    _, ext = os.path.splitext(path.lower())
    if ext == ".tflite":
        typ, obj, meta = load_tflite_model(path)
        loaded_model.update({"path": path, "type": "tflite", "obj": obj, "meta": {"input_details": meta}})
        return True, "tflite"
    if ext in (".pb",):  # if you have frozen graph or SavedModel folder
        typ, obj, meta = load_tensorflow_model(path)
        loaded_model.update({"path": path, "type": "tf", "obj": obj, "meta": {"input_shape": meta}})
        return True, "tf"
    if ext in (".pt", ".pth"):
        typ, obj, meta = load_torch_model(path)
        loaded_model.update({"path": path, "type": "torch", "obj": obj, "meta": {}})
        return True, "torch"
    return False, "unsupported"

# Endpoint: upload and load a model
@app.route("/upload_model", methods=["POST"])
def upload_model():
    """
    Accepts multipart/form-data with 'model_file' (file) and optional 'labels' (json string).
    Loads the model into memory so subsequent video inferences use it.
    """
    file = request.files.get("model_file")
    if not file:
        return jsonify({"error": "no file uploaded"}), 400

    filename = secure_filename(file.filename)
    if not allowed_file(filename, ALLOWED_MODEL_EXT):
        return jsonify({"error": f"invalid extension, allowed: {ALLOWED_MODEL_EXT}"}), 400

    save_path = os.path.join(MODEL_DIR, filename)
    file.save(save_path)

    success, typ = load_model_for_path(save_path)
    if not success:
        return jsonify({"error": "failed to load model", "type": typ}), 500

    return jsonify({"status": "model_loaded", "type": typ, "path": save_path})

# Endpoint: upload video (runs inference after upload)
@app.route("/upload_video", methods=["POST"])
def upload_video():
    """
    Accepts multipart/form-data with 'video_file' (file) and optional JSON:
      - frame_sample_rate: process 1 frame every N frames (default 10)
      - resize: integer for frame resize short side (default 224)
    Returns: JSON result with timeline, aggregate stats, example frames paths and textual explanation.
    """
    file = request.files.get("video_file")
    if not file:
        return jsonify({"error": "no video uploaded"}), 400

    filename = secure_filename(file.filename)
    if not allowed_file(filename, ALLOWED_VIDEO_EXT):
        return jsonify({"error": "invalid video extension"}), 400

    save_path = os.path.join(VIDEO_DIR, filename)
    file.save(save_path)

    # Read optional params
    try:
        frame_sample_rate = int(request.form.get("frame_sample_rate", 10))  # 1 in N frames
    except Exception:
        frame_sample_rate = 10
    try:
        resize_short = int(request.form.get("resize", 224))
    except Exception:
        resize_short = 224

    # Check model loaded
    if loaded_model.get("obj") is None:
        return jsonify({"error": "no model loaded, upload model first (/upload_model)"}), 400

    # Run simple frame-based inference pipeline:
    results = run_inference_on_video(save_path, frame_sample_rate=frame_sample_rate, resize_short=resize_short)

    # Example: save a few key frames (top-N by score)
    key_frame_paths = []
    for i, tup in enumerate(results.get("top_frames", [])[:5]):
        idx, score = tup
        # results['frames'] contains file paths written earlier
        key_frame_paths.append(results["frames"][idx])

    # Build explanation text
    explanation = build_explanation(loaded_model, results)

    payload = {
        "video_path": save_path,
        "model": {"path": loaded_model["path"], "type": loaded_model["type"], "meta": loaded_model["meta"]},
        "summary": results["summary"],
        "timeline": results["timeline"],
        "top_frames": key_frame_paths,
        "explanation": explanation
    }
    return jsonify(payload)
def preprocess_frame_for_model(frame, target_short=224):
    """
    Generic preprocessing: resize (keeping aspect), center crop to square, normalize to [0,1].
    Adjust this to match your model's training preprocessing exactly.
    """
    import cv2
    h, w = frame.shape[:2]
    # resize shortest side to target_short
    if h < w:
        new_h = target_short
        new_w = int(w * target_short / h)
    else:
        new_w = target_short
        new_h = int(h * target_short / w)
    frame_resized = cv2.resize(frame, (new_w, new_h))
    # center crop square
    sh, sw = frame_resized.shape[:2]
    startx = (sw - target_short) // 2
    starty = (sh - target_short) // 2
    crop = frame_resized[starty:starty+target_short, startx:startx+target_short]
    arr = crop.astype("float32") / 255.0
    # model may expect NHWC
    return arr  # shape (target_short, target_short, 3)

def run_inference_on_video(video_path, frame_sample_rate=10, resize_short=224):
    """
    Read video, sample frames, run model inference on each sampled frame.
    Returns:
      - timeline: list of {"frame_index": idx, "time_sec": t, "score": score}
      - summary: aggregated stats, e.g., average score, top score
      - frames: saved sample image paths (so frontend can show them)
    Note: This is a simple frame-level inference example. For sequence models you will need a different pipeline.
    """
    import cv2, os, numpy as np, math, tempfile
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    sampled_indices = list(range(0, total_frames, frame_sample_rate))
    timeline = []
    frames_saved = []
    scores = []

    # Prepare any model-specific tools
    model_type = loaded_model.get("type")
    model_obj = loaded_model.get("obj")

    # If tflite, we will use interpreter API
    if model_type == "tflite":
        interpreter = model_obj
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        input_shape = input_details[0]['shape']  # e.g. [1,224,224,3]
    else:
        input_shape = None

    # Temporary folder to put example images
    tmp_dir = os.path.join(VIDEO_DIR, "frames")
    os.makedirs(tmp_dir, exist_ok=True)

    for idx in sampled_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        # Preprocess
        arr = preprocess_frame_for_model(frame, target_short=resize_short)  # HWC 224
        # Prepare model input
        if model_type == "tflite":
            inp = np.expand_dims(arr.astype(np.float32), axis=0)
            interpreter.set_tensor(input_details[0]['index'], inp)
            interpreter.invoke()
            out = interpreter.get_tensor(output_details[0]['index'])
            # assume out shape [1, num_classes] or [1,1] for score
            score = float(out[0].max()) if out.ndim > 1 else float(out[0])
        elif model_type == "tf":
            model = model_obj
            bat = np.expand_dims(arr, axis=0)
            pred = model.predict(bat)
            score = float(np.max(pred)) if pred.ndim > 1 else float(pred[0])
        elif model_type == "torch":
            import torch
            model = model_obj
            bat = np.transpose(arr, (2,0,1))  # to CHW
            bat = np.expand_dims(bat, 0)
            bat = torch.tensor(bat, dtype=torch.float32)
            with torch.no_grad():
                out = model(bat)
                out_np = out.numpy()
                score = float(out_np.max()) if out_np.ndim>1 else float(out_np[0])
        else:
            score = 0.0

        time_sec = idx / (fps or 25.0)
        timeline.append({"frame_index": idx, "time_sec": time_sec, "score": score})
        scores.append(score)

        # Save a small thumbnail for the frontend to show later
        fn = os.path.join(tmp_dir, f"frame_{idx}.jpg")
        cv2.imwrite(fn, cv2.resize(frame, (320, 320)))
        frames_saved.append(fn)

    cap.release()

    if len(scores) == 0:
        summary = {"avg_score": None, "max_score": None, "num_samples": 0}
    else:
        summary = {"avg_score": float(np.mean(scores)), "max_score": float(np.max(scores)), "num_samples": len(scores)}

    # determine top frames indices sorted by score desc
    top_idx_sorted = sorted(range(len(timeline)), key=lambda i: timeline[i]["score"], reverse=True)
    top_frames = [(i, timeline[i]["score"]) for i in top_idx_sorted]

    return {"timeline": timeline, "summary": summary, "frames": frames_saved, "top_frames": top_frames}
def build_explanation(model_info, results):
    """
    Create a human-readable explanation of how the model was run and why it returned its decision.
    """
    model_type = model_info.get("type")
    model_path = model_info.get("path")
    summary = results.get("summary", {})
    avg = summary.get("avg_score")
    mx = summary.get("max_score")

    explanation_lines = []
    explanation_lines.append(f"Model loaded: {os.path.basename(model_path)} (type={model_type}).")
    explanation_lines.append(f"Inference method: frame-level classification. We sampled {summary.get('num_samples',0)} frames and ran the model on each sampled frame.")
    if avg is None:
        explanation_lines.append("No frames were successfully processed; check the uploaded video and try again.")
        return "\n".join(explanation_lines)

    explanation_lines.append(f"Average model score across sampled frames: {avg:.4f}. Highest observed score: {mx:.4f}.")
    explanation_lines.append("Timeline: the server ranked sampled frames by model score and saved the top frames. Use these frames to inspect what the model considered highly-scored.")
    explanation_lines.append("How to interpret scores:")
    explanation_lines.append("- If your model outputs class probabilities, the score shown is the top class probability for each sample.")
    explanation_lines.append("- High scores mean the model is strongly confident of the predicted class at that timestamp.")
    explanation_lines.append("Limitations:")
    explanation_lines.append("- This pipeline runs a per-frame classifier. If your model expects a temporal window (e.g., 2 seconds), you should provide a sequence-based pipeline.")
    explanation_lines.append("- Preprocessing must match model training (resize, normalization). Customize `preprocess_frame_for_model` accordingly.")
    explanation_lines.append("Next steps: You can adjust `frame_sample_rate` to sample more/less frequently, increase `resize` to match model input, or use an audio-driven pipeline if your model uses audio.")

    return "\n".join(explanation_lines)
