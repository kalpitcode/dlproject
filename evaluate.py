"""
Accuracy test: score YOLOv8 on labelled images it was not trained on.

Uses a fixed random sample of the COCO val2017 set and reports mean average
precision (mAP), the standard measure of detection accuracy.

Usage:
    python evaluate.py                          # 500 images, PyTorch and OpenVINO
    python evaluate.py --images 1000 --backend openvino
"""

import argparse
import io
import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from models import fetch, load_yolo

# This host only has a certificate for its storage provider's name, hence http.
COCO = "http://images.cocodataset.org"
DATA = Path(__file__).resolve().parent / "datasets"


class RemoteFile(io.RawIOBase):
    """Read-only remote file, so one member of a large zip can be fetched alone."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        last = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{last}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def load_annotations():
    path = DATA / "instances_val2017.json"
    if not path.is_file():
        print("[INFO] Downloading COCO val2017 labels...")
        DATA.mkdir(parents=True, exist_ok=True)
        remote = io.BufferedReader(RemoteFile(f"{COCO}/annotations/annotations_trainval2017.zip"), 1 << 20)
        with zipfile.ZipFile(remote) as z:
            data = z.read("annotations/instances_val2017.json")
        path.write_bytes(data)
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(n_images, seed=0):
    """Write a sample in YOLO format and return the path of its dataset file."""
    coco = load_annotations()
    categories = sorted(coco["categories"], key=lambda c: c["id"])
    class_index = {c["id"]: i for i, c in enumerate(categories)}
    images = random.Random(seed).sample(sorted(coco["images"], key=lambda i: i["id"]), n_images)

    root = DATA / f"coco_val_{n_images}_{seed}"
    (root / "labels").mkdir(parents=True, exist_ok=True)
    lines = {i["id"]: [] for i in images}
    sizes = {i["id"]: (i["width"], i["height"]) for i in images}
    for a in coco["annotations"]:
        if a["image_id"] in lines and not a["iscrowd"]:
            w, h = sizes[a["image_id"]]
            x, y, bw, bh = a["bbox"]
            lines[a["image_id"]].append(
                f"{class_index[a['category_id']]} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} "
                f"{bw / w:.6f} {bh / h:.6f}")
    for i in images:
        (root / "labels" / f"{Path(i['file_name']).stem}.txt").write_text("\n".join(lines[i["id"]]))

    def download(i):
        fetch(f"{COCO}/val2017/{i['file_name']}", root / "images" / i["file_name"], quiet=True)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(download, images))

    names = {i: c["name"] for i, c in enumerate(categories)}
    config = root / "data.yaml"
    # JSON is valid YAML
    config.write_text(json.dumps({"path": str(root), "train": "images", "val": "images", "names": names}))
    return config


def main():
    parser = argparse.ArgumentParser(description="Measure YOLOv8 detection accuracy on COCO")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights (trusted files only)")
    parser.add_argument("--images", type=int, default=500, help="Sample size, up to 5000")
    parser.add_argument("--backend", choices=["pytorch", "openvino", "both"], default="both")
    args = parser.parse_args()

    config = prepare(args.images)
    rows = []
    for backend in ["pytorch", "openvino"] if args.backend == "both" else [args.backend]:
        box = load_yolo(args.model, backend).val(
            data=str(config), imgsz=640, device="cpu", workers=0, plots=False, verbose=False).box
        person = list(box.ap_class_index).index(0)
        rows.append((backend, box.map50, box.map, box.ap50[person], box.p[person], box.r[person]))

    print(f"\n{args.model} on {args.images} COCO val2017 images\n")
    print("| Backend | mAP50 | mAP50-95 | Person AP50 | Person precision | Person recall |")
    print("|---|---|---|---|---|---|")
    for backend, *scores in rows:
        print(f"| {backend} | " + " | ".join(f"{s:.3f}" for s in scores) + " |")


if __name__ == "__main__":
    main()
