"""
Evaluation Script — Measure detection performance on a video/image folder.

Usage:
    python evaluate.py                        # evaluate on sample webcam frames
    python evaluate.py --source video.mp4     # evaluate on video
"""

import cv2
import time
import argparse
import numpy as np
from ultralytics import YOLO


def evaluate(source=0, model_path="yolov8n.pt", conf=0.4, max_frames=300):
    """
    Collects FPS, detection count per frame, and confidence stats.
    Prints a summary table at the end.
    """

    model = YOLO(model_path)
    source = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {source}")
        return

    fps_list   = []
    det_counts = []
    conf_list  = []

    print(f"[INFO] Evaluating on {max_frames} frames...")
    frame_idx = 0

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        t0      = time.time()
        results = model(frame, conf=conf, verbose=False)
        t1      = time.time()

        elapsed = t1 - t0
        fps_list.append(1.0 / elapsed if elapsed > 0 else 0)

        boxes = results[0].boxes
        det_counts.append(len(boxes))

        if len(boxes) > 0:
            confs = boxes.conf.cpu().numpy()
            conf_list.extend(confs.tolist())

        frame_idx += 1

    cap.release()

    # ── Summary ────────────────────────────────────────────────────────────────
    fps_arr   = np.array(fps_list)
    det_arr   = np.array(det_counts)
    conf_arr  = np.array(conf_list) if conf_list else np.array([0.0])

    print("\n" + "="*48)
    print("        EVALUATION SUMMARY")
    print("="*48)
    print(f"  Frames processed      : {frame_idx}")
    print(f"  Avg FPS               : {fps_arr.mean():.2f}")
    print(f"  Min / Max FPS         : {fps_arr.min():.2f} / {fps_arr.max():.2f}")
    print(f"  Avg detections/frame  : {det_arr.mean():.2f}")
    print(f"  Max detections/frame  : {det_arr.max()}")
    print(f"  Avg confidence        : {conf_arr.mean():.3f}")
    print(f"  Min confidence        : {conf_arr.min():.3f}")
    print(f"  Max confidence        : {conf_arr.max():.3f}")
    print("="*48)
    print("\nNote: For mAP / IoU metrics, run:")
    print("  model.val()   after training on a labelled dataset.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 detection speed and stats")
    parser.add_argument("--source",     default="0",          help="Webcam index or video path")
    parser.add_argument("--model",      default="yolov8n.pt", help="YOLO weights")
    parser.add_argument("--conf",       type=float, default=0.4)
    parser.add_argument("--max_frames", type=int,   default=300)
    args = parser.parse_args()

    evaluate(
        source=args.source,
        model_path=args.model,
        conf=args.conf,
        max_frames=args.max_frames,
    )