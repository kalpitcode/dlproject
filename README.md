---
title: Restricted Zone Monitor
emoji: 🚧
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: agpl-3.0
---

# Restricted Zone Monitor

Watches a camera and raises an alert when a person steps into an area you mark.
Faces are hidden in the web app by default, and in the desktop pipeline with
`--blur-faces`.

![People walk through a room; the marked zone turns red when someone enters it](docs/demo.gif)

**[Try it in your browser](https://kalpitcode.github.io/dlproject/)**. Detection runs on your device, and your
pictures are never uploaded. The first visit downloads about 40 MB of models.

- **Web app:** use your browser's camera or a picture, draw a zone, get alerts
- **Desktop pipeline:** adds tracking, an alert log with snapshots, pose, facial
  expressions and scene captions
- **Measured:** accuracy on labelled images and speed on a laptop CPU, below

## Quick start

Needs Python 3.12 or newer (tested on 3.13). No GPU required.

```bash
python -m venv venv
venv\Scripts\activate            # Windows; on Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python app.py                    # then open http://127.0.0.1:5000
```

Desktop pipeline:

```bash
# Alert when someone enters the right half of the picture, with faces hidden
python ai_detect.py --openvino --blur-faces --zone "0.5,0 1,0 1,1 0.5,1" --no-emotion --no-pose --no-scene

# Every AI module, on a video file
python ai_detect.py --source video.mp4
```

Zone corners are fractions of the picture: `0,0` is the top left and `1,1` the
bottom right. Alerts go to `alerts/events.jsonl`, each with a snapshot. Run
`python ai_detect.py --help` for all options.

## How it works

```mermaid
flowchart LR
    F[Video frame] --> Y[YOLOv8 + tracking]
    F --> H[Face detector]
    Y --> P[Hide faces and heads]
    H --> P
    F -. newest frame .-> B[Background threads:<br/>expressions, pose, captions]
    Y --> Z{Feet inside<br/>the zone?}
    P --> D[Draw picture]
    B --> D
    Z -- new visit --> A[Alert + snapshot]
    D --> A
    D --> S[Screen or video]
```

- **One alert per visit.** A person must be in the zone for 3 frames in a row, and
  can only trigger another alert after 2 seconds outside it. This stops flickering
  detections from flooding the log.
- **Privacy fails safe.** The head area of every detected person is covered, even
  when no face is found. If the face detector cannot load, the program stops
  instead of showing faces.
- **Slow models do not hold up the video.** They run in threads that always take
  the newest frame and drop the ones they missed.

## Results

### Accuracy

YOLOv8n on 500 random images from COCO val2017, which it was not trained on:

| Backend | mAP50 | mAP50-95 | Person AP50 | Person precision | Person recall |
|---|---|---|---|---|---|
| PyTorch | 0.527 | 0.376 | 0.726 | 0.742 | 0.674 |
| OpenVINO | 0.527 | 0.376 | 0.726 | 0.742 | 0.674 |

Converting the model to OpenVINO did not change its accuracy. Recall shows the
main limit: at the threshold that best balances precision and recall, the model
misses about a third of labelled people.

### Speed

YOLO, expressions and pose together on a 768x432 video, Intel Core i7-1255U
laptop, plugged in:

| Setting | Median FPS | Range | Speed-up |
|---|---|---|---|
| Baseline (PyTorch, no threads) | 10.3 | 9.9-13.0 | 1.0x |
| Background threads | 19.6 | 17.2-19.9 | 1.9x |
| OpenVINO | 17.3 | 17.2-17.6 | 1.7x |
| OpenVINO + background threads | 42.6 | 41.9-43.0 | 4.1x |

In the browser version, one camera frame took about 130 ms on the same laptop. It
uses a smaller picture for live video (480 instead of 640 pixels), which lowers
recall for people from 0.67 to 0.60.

Laptop speeds vary between runs, so the settings take turns over several rounds.
With background threads, FPS is the video's frame rate; expressions and pose
update less often than that.

Reproduce with `python evaluate.py` and `python benchmark.py --source video.mp4`.

## Deployment

There are two ways to put the web app online. They share the same page.

| | Browser-only | Server |
|---|---|---|
| Runs on | GitHub Pages or any static host | Any Docker host |
| Detection | On the visitor's device | On the server |
| Pictures | Never leave the device | Sent to the server, not kept |
| Extras | None | Facial expressions, login, choice of models |

### Browser-only

[pages.yml](.github/workflows/pages.yml) builds, checks and publishes the site on
every push to `main`. In a fork, first set **Settings > Pages > Source** to
**GitHub Actions**. To build it yourself:

```bash
pip install -r web/requirements.txt
python web/build.py                       # writes site/
python web/check.py --browser chrome      # tests it in a real browser
```

YOLO runs through ONNX Runtime and the face detector through MediaPipe, both
compiled to WebAssembly. The libraries are pinned by checksum and served from the
site itself, so the page contacts no other server.

### Server

The Docker image includes its models, so the container starts without
downloading anything. It works on Hugging Face Spaces (the settings are at the
top of this file) or any Docker host:

```bash
docker build -t zone-monitor .
docker run -p 7860:7860 -e APP_PASSWORD=choose-one zone-monitor
```

| Variable | Default | Purpose |
|---|---|---|
| `APP_PASSWORD` | empty (no login) | Password for the whole app; any username works |
| `TRUSTED_PROXY_COUNT` | `0` | Number of reverse proxies in front of the app, so visitors are rate limited separately |
| `DETECTIONS_PER_MINUTE` | `120` | Limit per visitor; also sets the pace of the live camera |
| `ENABLE_EMOTION` | `1` | Set to `0` to save memory: TensorFlow is then never loaded |
| `ALLOWED_MODELS` | all; `yolov8n.pt` in Docker | YOLO models visitors can choose |
| `YOLO_BACKEND` | `pytorch`; `openvino` in Docker | Inference engine |

Hugging Face needs a paid plan to create a Docker Space. Browsers only allow camera
access over HTTPS, which hosting services provide.

## Security

These protect the server version:

- **Model allowlist:** YOLO weights are Python pickles, and Ultralytics can fetch
  them from a URL, so loading a client-chosen file could run arbitrary code. The
  server only loads models from a fixed list.
- **Upload limits:** 10 MB per request and 50 megapixels, checked from the header
  before decoding.
- **Rate limits** on detection and on password guesses.
- **Content Security Policy** with no inline scripts and no third-party requests.
- **Uploaded pictures are not kept** after the response is sent.

## Limitations

- People who are not detected are not hidden and do not raise alerts. Do not rely
  on this project as the only safety, security or privacy measure.
- Position is judged by the bottom of a person's box, so someone whose feet are
  out of view can be placed wrongly.
- The web app counts people in the zone and does not track individuals. It checks
  camera frames one at a time, so someone passing through quickly can be missed.
- Facial expression labels are a rough guess, not a reading of how someone feels,
  and their accuracy has not been measured here.

## Tests

```bash
pip install pytest
python -m pytest
```

The tests use fake models, so they run in seconds. CI also builds the Docker image
and checks it with the real models and no network access.

## Licence

[AGPL-3.0](LICENSE), because the project builds on
[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which uses that
licence. Demo footage: [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), shortened and annotated.
