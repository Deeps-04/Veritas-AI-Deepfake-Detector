# Veritas AI

A local-first web application built with Flask, PyTorch, and OpenCV to check whether uploaded images, videos, or live webcam feeds are real or AI-generated/manipulated.

Instead of relying on a single classifier—which either misses modern diffusion portraits or flags compressed phone photos as fake—the backend combines multiple vision models with camera EXIF checks and temporal frame smoothing.

## How It Works

```mermaid
flowchart LR
    subgraph Input["1. Media Input"]
        IMG["Image Upload<br/>(PNG, JPG, WEBP)"]
        VID["Video Upload<br/>(MP4, AVI, MOV, MKV)"]
        CAM["Live Webcam<br/>(MJPEG Stream)"]
    end

    subgraph Prep["2. Preprocessing"]
        EXIF["Camera EXIF Check<br/>(Make, Model, Exposure, ISO)"]
        SAMP["Uniform Frame Sampler<br/>(10 Frames per Clip)"]
        FACE["Haar Cascade Face Crop<br/>(+30% Portrait Padding)"]
    end

    subgraph Core["3. Models & Scoring"]
        ENS["65% Smaug (528x528) +<br/>35% dima806 ViT"]
        TOPK["Top-30% Suspicious<br/>Frame Average"]
        LIVE["Ateeqq SigLIP2 +<br/>6-Frame Rolling Buffer"]
    end

    OUT(["Result: Real / Fake<br/>+ Confidence %"])

    IMG --> EXIF --> ENS --> OUT
    VID --> SAMP --> ENS --> TOPK --> OUT
    CAM --> FACE --> LIVE --> OUT
```

### Pipeline Details

* **Image Analysis (`/upload-image`):** Runs a weighted ensemble combining `abacusai/Smaug-AI-Image-Detector` (65% weight, native `528×528` multi-crop) and `dima806/deepfake_vs_real_image_detection` (35% weight). Before classifying, Pillow inspects the file for physical camera EXIF tags (`Make`, `Model`, `ExposureTime`, `FNumber`, `ISOSpeedRatings`). If camera metadata is present, the `Fake` threshold shifts from `0.68` to `0.82` so mobile HDR and JPEG compression don't trigger false alarms.
* **Video Forensics (`/upload-video`):** Samples 10 evenly spaced frames via OpenCV and averages only the top 30% highest-scoring frames so short manipulated segments aren't diluted by clean frames.
* **Live Webcam (`/video_feed`):** Detects faces via Haar Cascades (`90×90 px` minimum), expands the crop by 30% to retain head/hair context, and runs `Ateeqq/ai-vs-human-image-detector` every 8th frame. Predictions are smoothed over a 6-frame `deque` (requiring at least 3 readings `>= 0.72` to flag `Fake`) and reset immediately if the face leaves the frame.
* **Local Execution & Privacy:** Model weights cache locally on first run (`~/.cache/huggingface`), after which all inference runs offline on CPU. Uploads are restricted to 50 MB, filtered by extension, and saved with 8-character UUID prefixes.

## Running Locally

```bash
git clone [https://github.com/Deeps-04/Veritas-AI-Deepfake-Detector.git](https://github.com/Deeps-04/Veritas-AI-Deepfake-Detector.git)
cd Veritas-AI-Deepfake-Detector

python -m venv venv
venv\Scripts\Activate.ps1        # Windows
# source venv/bin/activate      # macOS / Linux

pip install -r requirements.txt
python app.py
```

Visit `http://127.0.0.1:5000` and log in with `admin` / `admin123` (or `demo` / `demo123`).

> *Note: `Model_Training.ipynb` contains an earlier exploratory 4-layer CNN baseline (`256×256` RGB) kept for reference; `app.py` uses the pretrained ensemble above.*