"""
Model loading shared by the web app, the live pipeline and the evaluation scripts.

Run `python models.py` to download and convert everything the web app needs, so
that a deployed container never has to download models at startup.
"""

import os
import urllib.request
from pathlib import Path

from ultralytics import YOLO

MODEL_DIR = Path(__file__).resolve().parent / ".mediapipe_models"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)


def fetch(url: str, path: Path, quiet: bool = False) -> Path:
    """Download url to path once. A partial download is never left at path."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        if not quiet:
            print(f"[INFO] Downloading {path.name}...")
        urllib.request.urlretrieve(url, str(partial))
        os.replace(partial, path)
    return path


def face_model_path() -> Path:
    return fetch(FACE_MODEL_URL, MODEL_DIR / "blaze_face_short_range.tflite")


def load_yolo(weights: str = "yolov8n.pt", backend: str = "pytorch") -> YOLO:
    """
    Load YOLO weights for the given backend ("pytorch" or "openvino").

    OpenVINO is Intel's inference engine and is usually faster on a CPU. The
    weights are converted on first use and cached next to the original file.
    Only pass trusted weights: loading a .pt file can run code inside it.
    """
    if backend == "pytorch":
        return YOLO(weights)
    if backend != "openvino":
        raise ValueError(f"Unknown backend: {backend}")

    converted = Path(weights).with_name(Path(weights).stem + "_openvino_model")
    if not (converted / "metadata.yaml").is_file():
        # dynamic=True keeps rectangular input, so frames need no square padding
        YOLO(weights).export(format="openvino", dynamic=True)
    return YOLO(str(converted), task="detect")


if __name__ == "__main__":
    face_model_path()
    load_yolo(backend="openvino")
    print("[INFO] Models ready.")
