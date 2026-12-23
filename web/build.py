"""
Build the browser-only site for GitHub Pages into site/.

Usage:
    pip install -r web/requirements.txt
    python web/build.py
"""

import base64
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from models import face_model_path, fetch, load_yolo

SITE = ROOT / "site"
CACHE = ROOT / ".web_cache"

# npm packages, pinned by version and checksum: (url, sha512, files to publish)
PACKAGES = [
    (
        "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz",
        "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw==",
        {
            "package/dist/ort.wasm.min.mjs": "ort.wasm.min.mjs",
            "package/dist/ort-wasm-simd-threaded.mjs": "ort-wasm-simd-threaded.mjs",
            "package/dist/ort-wasm-simd-threaded.wasm": "ort-wasm-simd-threaded.wasm",
        },
    ),
    (
        "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-1.5.0.tgz",
        "xO/MMBsBGxJAdFMWOh4B95tPC4sP1p7qIYL3M3Is69r/h7/Vc0dfYAj4+MQRXQDG8TwwPzflgldiH/2FGrX6EQ==",
        {
            "package/vision_bundle.mjs": "vision_bundle.mjs",
            "package/wasm/vision_wasm_internal.js": "vision_wasm_internal.js",
            "package/wasm/vision_wasm_internal.wasm": "vision_wasm_internal.wasm",
            "package/LICENSE": "LICENSE-mediapipe.txt",
        },
    ),
]

# Downloaded with a progress message before the first detection
MODEL_FILES = [
    "yolov8n.onnx",
    "ort-wasm-simd-threaded.wasm",
    "vision_wasm_internal.wasm",
    "blaze_face_short_range.tflite",
]


def add_package(url, sha512, files):
    archive = fetch(url, CACHE / url.rsplit("/", 1)[1])
    digest = base64.b64encode(hashlib.sha512(archive.read_bytes()).digest()).decode()
    if digest != sha512:
        archive.unlink()
        raise SystemExit(f"Checksum mismatch: {url}")
    with tarfile.open(archive) as tar:
        for member, name in files.items():
            (SITE / name).write_bytes(tar.extractfile(member).read())


def main():
    from app import APP_TITLE, SOURCE_URL  # imported late: it loads Flask

    shutil.rmtree(SITE, ignore_errors=True)
    shutil.copytree(ROOT / "static", SITE)
    for name in ("detector.js", "worker.js", "postprocess.js"):
        shutil.copy(ROOT / "web" / name, SITE / name)
    shutil.copy(ROOT / "LICENSE", SITE / "LICENSE.txt")
    for package in PACKAGES:
        add_package(*package)

    shutil.copy(face_model_path(), SITE)
    model = load_yolo("yolov8n.pt")
    labels = [model.names[i] for i in range(len(model.names))]
    exported = model.export(format="onnx", dynamic=True, simplify=False)
    shutil.move(exported, SITE / "yolov8n.onnx")

    manifest = {"labels": labels, "files": {n: (SITE / n).stat().st_size for n in MODEL_FILES}}
    (SITE / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    env = Environment(loader=FileSystemLoader(ROOT / "templates"), autoescape=True, undefined=StrictUndefined)
    html = env.get_template("index.html").render(
        title=APP_TITLE,
        source_url=SOURCE_URL,
        models=["yolov8n.pt"],
        emotion_enabled=False,
        interval_ms=0,
        in_browser=True,
        url_for=lambda endpoint, filename: filename,  # relative, for any base path
    )
    (SITE / "index.html").write_text(html, encoding="utf-8")
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file())
    print(f"[INFO] Built {SITE} ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
