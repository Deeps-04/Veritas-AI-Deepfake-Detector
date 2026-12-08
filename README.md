# Veritas AI — Multi-Modal Deepfake & AI-Generated Media Detector

Veritas AI is a full-stack, privacy-first computer vision web application built with **Python**, **Flask**, **PyTorch**, **Hugging Face Transformers**, and **OpenCV**. It detects AI-generated imagery and face-swap deepfakes across **static images**, **uploaded videos**, and **real-time webcam feeds** using a calibrated multi-model Vision Transformer ensemble.

---

## Key Features

- **Calibrated Two-Model Image Ensemble:** Combines `abacusai/Smaug-AI-Image-Detector` (native `528×528` multi-crop AI detector, **65% weight**) with `dima806/deepfake_vs_real_image_detection` (ViT face-swap specialist, **35% weight**) using a `0.68` weighted decision threshold (`0.88` peak override).
- **Camera EXIF False-Positive Guardrail:** Inspects uploaded images via Pillow (`ExifTags`) for 5 physical camera metadata tags (`Make`, `Model`, `ExposureTime`, `FNumber`, `ISOSpeedRatings`). When authentic camera metadata is detected, thresholds automatically rise to `0.82` weighted (`0.95` peak) to reduce false positives on real smartphone photography.
- **Top-30% Video Deepfake Forensics:** Extracts **10 uniformly spaced frames** per video (`MP4`, `AVI`, `MOV`, `MKV`) via OpenCV and averages only the **top 30% highest-scoring frames** so localized deepfake edits are not diluted by unedited segments.
- **Stabilized Real-Time Webcam Detection:** Detects faces using OpenCV Haar Cascades (`90×90 px` minimum face size) with **30% portrait context padding**, evaluates every **8th frame** with `Ateeqq/ai-vs-human-image-detector`, smooths scores across a **6-frame rolling buffer** (`≥ 3` consecutive readings `≥ 0.72`), and resets state immediately when no face is visible to eliminate flickering.
- **Local-First Privacy & Input Hardening:** All models execute locally on CPU after initial Hugging Face cache download—zero user images, videos, or webcam frames leave the machine. Includes session-based login, `50 MB` max upload limits, extension whitelisting, and 8-character UUID filename prefixes.

---

## System Architecture & Engineering Parameters

| Component | Implementation Details |
| :--- | :--- |
| **Backend & Security** | Python, Flask, Werkzeug (`secure_filename` + 8-char UUID prefix), session auth, `50 MB` upload cap |
| **Frontend UI** | HTML5, CSS3, Bootstrap 5, Font Awesome, Jinja2 |
| **Image & Video Models** | `abacusai/Smaug-AI-Image-Detector` (65% weight) + `dima806/deepfake_vs_real_image_detection` (35% weight) |
| **Live Webcam Model** | `Ateeqq/ai-vs-human-image-detector` (SigLIP2 architecture optimized for real-time CPU inference) |
| **Decision Thresholds** | Standard: `0.68` weighted / `0.88` peak • With Camera EXIF (`5` tags): `0.82` weighted / `0.95` peak |
| **Video Aggregation** | `10` uniformly sampled frames per clip; averages the **top `30%`** most suspicious frames |
| **Live Face Tracking** | Haar Cascade (`90×90 px` min), `30%` crop padding, inference every `8th` frame, `6-frame` rolling average |
| **Supported Formats** | Images: `.png`, `.jpg`, `.jpeg`, `.webp` • Videos: `.mp4`, `.avi`, `.mov`, `.mkv` |

---

## Project Structure

```text
Veritas-AI-Deepfake-Detector/
├── app.py                     # Flask backend, ensemble inference, EXIF & webcam pipelines
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── .gitignore                 # Excludes virtual environments, weights, and user uploads
├── Model_Training.ipynb       # Exploratory 4-layer CNN baseline notebook (256x256 RGB)
├── static/
│   └── uploads/
│       └── .gitkeep           # Runtime directory for temporary upload processing
└── templates/
    ├── login.html             # Session authentication page
    ├── home.html              # Multi-modal upload & live detection dashboard
    ├── image_result.html      # Image classification & confidence view
    ├── video_result.html      # Video authenticity score & progress bar view
    └── live.html              # Real-time MJPEG webcam stream view
```

---

## Local Setup & Installation

```bash
# 1. Clone the repository
git clone [https://github.com/Deeps-04/Veritas-AI-Deepfake-Detector.git](https://github.com/Deeps-04/Veritas-AI-Deepfake-Detector.git)
cd Veritas-AI-Deepfake-Detector

# 2. Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
python app.py
```

Open `http://127.0.0.1:5000` in your browser and sign in using the local demo credentials:
- **Username:** `admin` | **Password:** `admin123`
- **Username:** `demo` | **Password:** `demo123`

*(Note: On first launch, Hugging Face `transformers` and `huggingface_hub` will download the pretrained model weights to your local cache before running offline CPU inference.)*