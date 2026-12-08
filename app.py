import os
import sys
import uuid
import tempfile
from collections import deque

import cv2
import numpy as np
from PIL import Image, ExifTags
from flask import Flask, render_template, request, redirect, url_for, session, Response
from werkzeug.utils import secure_filename
from transformers import pipeline
from huggingface_hub import snapshot_download

# --- App & Path Setup ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or os.urandom(24)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB limit

ALLOWED_IMAGE_EXT = {"png", "jpg", "jpeg", "webp"}
ALLOWED_VIDEO_EXT = {"mp4", "avi", "mov", "mkv"}

USERS = {
    "admin": "admin123",
    "demo": "demo123",
}

# --- Load Detection Models ---
print("Loading Model 1 (Smaug Native 528x528 AI Detector)...")
SMAUG_REPO = snapshot_download("abacusai/Smaug-AI-Image-Detector")
if SMAUG_REPO not in sys.path:
    sys.path.insert(0, SMAUG_REPO)
from smaug_image_detect import SmaugImageDetect

smaug_detector = SmaugImageDetect.from_pretrained("abacusai/Smaug-AI-Image-Detector")

print("Loading Model 2 (Deepfake Face-Swap Detector)...")
df_detector = pipeline("image-classification", model="dima806/deepfake_vs_real_image_detection")

print("Loading Model 3 (Fast Live Webcam Detector)...")
live_detector = pipeline("image-classification", model="Ateeqq/ai-vs-human-image-detector")

print("All models loaded successfully!")

# OpenCV Face Detector for Live Webcam Mode
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# --- Helper Functions ---
def allowed_file(filename, allowed_set):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_set


def save_uploaded_file(file):
    ext = file.filename.rsplit(".", 1)[1].lower()
    safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}"
    if not safe_name.endswith(f".{ext}"):
        safe_name = f"{uuid.uuid4().hex[:12]}.{ext}"
    full_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    file.save(full_path)
    return safe_name, full_path


def has_camera_exif(image_path):
    """Checks if the image file contains physical camera EXIF metadata."""
    try:
        with Image.open(image_path) as img:
            exif = img.getexif()
            if not exif:
                return False
            camera_tags = {"Make", "Model", "ExposureTime", "FNumber", "ISOSpeedRatings"}
            found_tags = {ExifTags.TAGS.get(tag_id, "") for tag_id in exif.keys()}
            return bool(camera_tags.intersection(found_tags))
    except Exception:
        return False


def get_smaug_probability(bgr_image, image_path=None):
    """Scores image using native 528x528 multi-crop Smaug detector."""
    if image_path and os.path.exists(image_path):
        return float(smaug_detector(image_path))

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        temp_path = tmp.name
    try:
        cv2.imwrite(temp_path, bgr_image)
        return float(smaug_detector(temp_path))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def get_pipeline_fake_prob(detector_pipe, pil_img):
    """Extracts synthetic/fake probability [0.0, 1.0] from a HF pipeline."""
    results = detector_pipe(pil_img)
    fake_prob = 0.0
    real_prob = 0.0

    for item in results:
        lbl = item["label"].lower()
        if any(k in lbl for k in ("ai", "fake", "deepfake", "artificial")):
            fake_prob = float(item["score"])
        elif any(k in lbl for k in ("hum", "real", "realism")):
            real_prob = float(item["score"])

    if fake_prob == 0.0 and real_prob > 0.0:
        fake_prob = 1.0 - real_prob
    return fake_prob


def predict_ensemble(bgr_image, image_path=None, has_exif=False):
    """
    Combines Smaug (AI-generated) and dima806 (deepfake) using calibrated
    weighted thresholds and camera EXIF protection.
    """
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    p_ai = get_smaug_probability(bgr_image, image_path=image_path)
    p_df = get_pipeline_fake_prob(df_detector, pil_img)

    weighted_fake = (0.65 * p_ai) + (0.35 * p_df)
    peak_fake = max(p_ai, p_df)

    # Physical camera EXIF metadata raises the threshold needed to classify as Fake
    weighted_threshold = 0.82 if has_exif else 0.68
    peak_threshold = 0.95 if has_exif else 0.88

    if weighted_fake >= weighted_threshold or peak_fake >= peak_threshold:
        label = "Fake"
        effective_score = max(weighted_fake, peak_fake)
        confidence = round(effective_score * 100, 1)
    else:
        label = "Real"
        confidence = max(51.0, round((1.0 - weighted_fake) * 100, 1))

    return label, confidence, weighted_fake, p_ai, p_df


# --- Authentication Routes ---
@app.route("/", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("home"))

    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if USERS.get(username) == password:
            session["user"] = username
            return redirect(url_for("home"))
        error = "Invalid credentials. Use admin / admin123."

    return render_template("login.html", error=error)


@app.route("/home")
def home():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("home.html")


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


# --- Image & Video Analysis Routes ---
@app.route("/upload-image", methods=["POST"])
def upload_image():
    if "user" not in session:
        return redirect(url_for("login"))

    file = request.files.get("file")
    if not file or file.filename == "" or not allowed_file(file.filename, ALLOWED_IMAGE_EXT):
        return redirect(url_for("home"))

    safe_name, save_path = save_uploaded_file(file)
    img = cv2.imread(save_path)
    if img is None:
        return redirect(url_for("home"))

    camera_exif = has_camera_exif(save_path)
    label, confidence, _, p_ai, p_df = predict_ensemble(
        img, image_path=save_path, has_exif=camera_exif
    )

    print(
        f"[Image Analysis] {safe_name} | Smaug AI: {p_ai*100:.1f}% | "
        f"Deepfake: {p_df*100:.1f}% | Camera EXIF: {camera_exif} -> {label} ({confidence}%)"
    )

    icon = (
        "fa-exclamation-triangle text-danger"
        if label == "Fake"
        else "fa-check-circle text-success"
    )

    return render_template(
        "image_result.html",
        result=label,
        confidence=confidence,
        icon=icon,
        filepath=f"static/uploads/{safe_name}",
    )


@app.route("/upload-video", methods=["POST"])
def upload_video():
    if "user" not in session:
        return redirect(url_for("login"))

    file = request.files.get("file")
    if not file or file.filename == "" or not allowed_file(file.filename, ALLOWED_VIDEO_EXT):
        return redirect(url_for("home"))

    _, save_path = save_uploaded_file(file)

    cap = cv2.VideoCapture(save_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_samples = 10
    step = max(1, total_frames // max_samples) if total_frames > 0 else 10

    fake_probs = []
    frame_idx = 0

    while cap.isOpened() and len(fake_probs) < max_samples:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            _, _, weighted_fake, _, _ = predict_ensemble(frame, has_exif=False)
            fake_probs.append(weighted_fake)
        frame_idx += 1

    cap.release()

    if not fake_probs:
        return redirect(url_for("home"))

    # Average the top 30% most suspicious frames so partial deepfake edits aren't diluted
    sorted_probs = sorted(fake_probs, reverse=True)
    top_k = max(1, int(len(sorted_probs) * 0.3))
    score_fake = float(np.mean(sorted_probs[:top_k]))

    if score_fake >= 0.68:
        percentage = round(score_fake * 100, 1)
        result_text = f"Fake ({percentage}%)"
        progress_color = "danger"
    else:
        percentage = round((1.0 - score_fake) * 100, 1)
        result_text = f"Real ({percentage}%)"
        progress_color = "success"

    return render_template(
        "video_result.html",
        result=result_text,
        percentage=percentage,
        progress_color=progress_color,
    )


# --- Live Webcam Stream ---
def generate_webcam_frames():
    cap = cv2.VideoCapture(0)
    frame_count = 0
    recent_fake_probs = deque(maxlen=6)
    last_label, last_conf = "Real", 0.0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            h_img, w_img, _ = frame.shape
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(90, 90))

            if len(faces) == 0:
                recent_fake_probs.clear()
                cv2.putText(
                    frame,
                    "No Face Detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 215, 255),
                    2,
                )
            else:
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

                if frame_count % 8 == 0:
                    pad_w, pad_h = int(w * 0.3), int(h * 0.3)
                    x1, y1 = max(0, x - pad_w), max(0, y - pad_h)
                    x2, y2 = min(w_img, x + w + pad_w), min(h_img, y + h + pad_h)
                    face_crop = frame[y1:y2, x1:x2]

                    rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb)
                    fake_prob = get_pipeline_fake_prob(live_detector, pil_img)
                    recent_fake_probs.append(fake_prob)

                    avg_fake = float(np.mean(recent_fake_probs))
                    if len(recent_fake_probs) >= 3 and avg_fake >= 0.72:
                        last_label = "Fake"
                        last_conf = round(avg_fake * 100, 1)
                    else:
                        last_label = "Real"
                        last_conf = round((1.0 - avg_fake) * 100, 1)

                if len(recent_fake_probs) == 0:
                    color = (0, 215, 255)
                    text = "Scanning Face..."
                else:
                    color = (0, 255, 0) if last_label == "Real" else (0, 0, 255)
                    text = f"{last_label} ({last_conf}%)"

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            frame_count += 1

            ret, buffer = cv2.imencode(".jpg", frame)
            if not ret:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        cap.release()


@app.route("/live-video")
def live_video():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("live.html")


@app.route("/video_feed")
def video_feed():
    if "user" not in session:
        return redirect(url_for("login"))
    return Response(
        generate_webcam_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    app.run(debug=False)