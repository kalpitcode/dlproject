"""
Real-Time Object Detection Using YOLOv8
Deep Learning Project

Usage:
    python detect.py                    # Webcam (default)
    python detect.py --source video.mp4 # Video file
    python detect.py --source 0         # Webcam index 0
"""

import cv2
import time
import argparse
from ultralytics import YOLO


def run_detection(source=0, model_path="yolov8n.pt", conf=0.4, save=False):
    """
    Run real-time object detection on webcam or video file.

    Args:
        source    : webcam index (int) or video file path (str)
        model_path: path to YOLO model weights
        conf      : confidence threshold (0–1)
        save      : save output video to 'output.mp4'
    """

    # ── 1. Load Model ──────────────────────────────────────────────────────────
    print(f"[INFO] Loading model: {model_path}")
    model = YOLO(model_path)
    print(f"[INFO] Model loaded. Classes: {len(model.names)}")

    # ── 2. Open Video Source ───────────────────────────────────────────────────
    source = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"[INFO] Source: {width}x{height} @ {fps_in:.1f} FPS")

    # ── 3. Optional: Video Writer ──────────────────────────────────────────────
    writer = None
    if save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter("output.mp4", fourcc, fps_in, (width, height))
        print("[INFO] Saving output to output.mp4")

    # ── 4. Detection Loop ──────────────────────────────────────────────────────
    frame_count  = 0
    fps_display  = 0.0
    prev_time    = time.time()

    print("[INFO] Press 'q' to quit, 's' to save a screenshot")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of source.")
            break

        frame_count += 1

        # ── 5. Run YOLO inference ──────────────────────────────────────────────
        results = model(frame, conf=conf, verbose=False)

        # ── 6. Draw Bounding Boxes ─────────────────────────────────────────────
        annotated = results[0].plot()   # built-in drawing (boxes + labels)

        # ── 7. Compute & Display FPS ───────────────────────────────────────────
        cur_time     = time.time()
        elapsed      = cur_time - prev_time
        prev_time    = cur_time
        fps_display  = 1.0 / elapsed if elapsed > 0 else 0

        cv2.putText(
            annotated,
            f"FPS: {fps_display:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )

        # Object count overlay
        n_objects = len(results[0].boxes)
        cv2.putText(
            annotated,
            f"Objects: {n_objects}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 200, 255),
            2,
        )

        # ── 8. Show Frame ──────────────────────────────────────────────────────
        cv2.imshow("YOLOv8 Real-Time Detection  (press q to quit)", annotated)

        if writer:
            writer.write(annotated)

        # Key controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[INFO] Quit requested.")
            break
        elif key == ord("s"):
            fname = f"screenshot_{frame_count}.jpg"
            cv2.imwrite(fname, annotated)
            print(f"[INFO] Screenshot saved: {fname}")

    # ── 9. Cleanup ─────────────────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Done. Processed {frame_count} frames.")


# ── CLI ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 Real-Time Object Detection")
    parser.add_argument("--source", default="0",       help="Webcam index or video path")
    parser.add_argument("--model",  default="yolov8n.pt", help="YOLO model weights")
    parser.add_argument("--conf",   type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--save",   action="store_true",    help="Save output video")
    args = parser.parse_args()

    run_detection(
        source=args.source,
        model_path=args.model,
        conf=args.conf,
        save=args.save,
    )