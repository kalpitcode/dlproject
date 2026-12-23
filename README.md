---
title: Yolo Object Detector
emoji: 🌍
colorFrom: yellow
colorTo: red
sdk: docker
pinned: false
license: openrail
---

# YOLOv8 AI Object Detection (Evaluator Demo)

Real-time object detection project built with **YOLOv8**, with:
- command-line detection on webcam/video
- evaluation script for FPS and detection statistics
- a clean Flask website for live demo and image upload

This repo is designed to be easy to run during evaluation.

## What This Project Demonstrates

- **Real-time inference** using pretrained YOLOv8 models
- **Computer vision pipeline** with OpenCV frame capture + annotation
- **Performance measurement** (FPS, detections/frame, confidence stats)
- **Web deployment basics** using Flask for interactive demos
- **Optional AI modules** in `ai_detect.py`:
  - emotion detection
  - pose estimation
  - scene description

## Project Structure

```text
dlproject/
├── app.py                  # Flask web app (live stream + image upload demo)
├── detect.py               # CLI real-time detection (webcam/video)
├── evaluate.py             # CLI evaluation metrics (FPS/stats)
├── ai_detect.py            # Advanced AI version with optional modules
├── emotion.py              # Emotion detection shared by app.py and ai_detect.py
├── tests/                  # Automated tests (models are faked, so they run fast)
├── templates/index.html    # Web UI
├── static/styles.css       # Web UI styling
├── requirements.txt        # Dependencies
└── README.md               # This file
```

## Quick Start (Recommended for Evaluation)

### 1) Create and activate virtual environment

**Windows (PowerShell):**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Run the web demo

```bash
python app.py
```

Open: `http://127.0.0.1:5000/`

## Demo Workflow for Evaluator

1. Open web app home page.
2. Start **Live webcam** stream.
3. Change confidence slider and model (`yolov8n/s/m`) to show speed vs quality tradeoff.
4. Upload a sample image and show annotated output.
5. (Optional) run CLI evaluation:
   ```bash
   python evaluate.py --source 0 --max_frames 300
   ```

## CLI Usage

### Real-time detection
```bash
python detect.py
python detect.py --source your_video.mp4
python detect.py --source your_video.mp4 --save
python detect.py --conf 0.5
```

### Evaluation
```bash
python evaluate.py
python evaluate.py --source your_video.mp4 --max_frames 500
```

### Advanced AI pipeline
```bash
python ai_detect.py
python ai_detect.py --no-scene
python ai_detect.py --no-emotion
python ai_detect.py --no-pose
python ai_detect.py --every 3      # emotion/pose on every 3rd frame
```

YOLO runs on every frame. With `--every N`, emotion and pose run on every Nth
frame and their last results stay on screen in between, which trades freshness
for speed. To measure the effect on your machine, compare the average FPS of:

```bash
python ai_detect.py --source your_video.mp4 --no-scene --no-display --max-frames 200 --every 1
python ai_detect.py --source your_video.mp4 --no-scene --no-display --max-frames 200 --every 3
```

### Tests
```bash
pip install pytest
python -m pytest
```

## Security

The web app treats every request as untrusted:

- **Model allowlist:** YOLO weights are Python pickles, and Ultralytics can fetch
  them from a URL, so loading a client-chosen file could run arbitrary code. Only
  `yolov8n.pt`, `yolov8s.pt` and `yolov8m.pt` are accepted.
- **Upload limits:** 10 MB per request and 50 megapixels per image.
- **Input checks:** invalid values get a JSON 4xx response instead of a crash.

- **Rate limits:** 10 detections and 60 page loads per minute for each visitor.
- **Login:** set `APP_PASSWORD` to require a password (any username works).
- **Webcam:** `/video-feed` opens the *server's* camera, so it is off unless the
  app runs locally with `python app.py`, or `ENABLE_WEBCAM=1` is set.

| Variable | Default | Purpose |
|---|---|---|
| `APP_PASSWORD` | empty (no login) | Password for the whole app |
| `ENABLE_WEBCAM` | on for local runs, off when hosted | Allow the live camera stream |
| `TRUSTED_PROXY_COUNT` | `0` | Number of reverse proxies in front of the app, so visitors are rate limited separately |

When hosting the app, set `APP_PASSWORD` and serve it over HTTPS, because the
browser sends the password with every request.

## Notes

- Default model is `yolov8n.pt` for fast CPU inference.
- First run may download model weights automatically.
- If webcam is busy, close apps like Zoom/Teams/Camera and retry.

## Troubleshooting

- **`ModuleNotFoundError: ultralytics`**  
  Ensure virtual environment is active and reinstall:
  ```bash
  pip install -r requirements.txt
  ```

- **NumPy / PyTorch mismatch errors**  
  Reinstall the pinned stack:
  ```bash
  pip install --upgrade "numpy>=2,<3" "torch>=2.4" "torchvision>=0.19"
  ```

- **Webcam cannot open**  
  Try another camera index:
  ```bash
  python detect.py --source 1
  ```

## How It Works

```text
Video frame -> resize -> YOLOv8 (80 COCO classes) -> non-maximum suppression
            -> draw boxes -> display with FPS counter
```

## Tech Stack

- Python
- Ultralytics YOLOv8
- OpenCV
- NumPy / PyTorch
- Flask (web demo)

## References

- [Ultralytics YOLO Docs](https://docs.ultralytics.com/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [COCO Dataset](https://cocodataset.org/)

