"""
AI-Powered Object Detection — Advanced Version
Adds three AI modules on top of YOLOv8:
  1. Emotion Detection  — detects face emotions (happy, sad, angry, etc.)
  2. Pose Estimation    — draws 33 body keypoints as a skeleton
  3. Scene Description  — generates a natural language caption of the scene

Usage:
    python ai_detect.py                      # webcam
    python ai_detect.py --source video.mp4   # video file
    python ai_detect.py --no-emotion         # skip emotion (faster)
    python ai_detect.py --no-scene           # skip scene caption (faster)

Controls while running:
    q  — quit
    s  — save screenshot
    d  — force refresh scene description now
"""

import cv2
import sys
import time
import argparse
import threading
import numpy as np


def _verify_torch_numpy():
    """
    Fail fast when PyTorch cannot use the installed NumPy (e.g. torch 2.2 + numpy 2.x).
    """
    try:
        import torch
    except ImportError:
        return
    try:
        torch.from_numpy(np.zeros((1,), dtype=np.uint8))
    except RuntimeError as e:
        err = str(e).lower()
        if "numpy" in err:
            print(
                "[ERROR] PyTorch and NumPy are incompatible in this venv.\n"
                "        (Common after FER/facenet-pytorch pins an older torch.)\n"
                "  With venv activated, run:\n"
                '    pip install --upgrade "numpy>=2,<3" "torch>=2.4" "torchvision>=0.19"\n'
                "  Then try again."
            )
            sys.exit(1)
        raise


_verify_torch_numpy()
from ultralytics import YOLO


def _try_create_emotion_detector():
    """FER + TensorFlow stack; only imported when emotion is enabled."""
    try:
        from fer import FER
    except Exception as e:
        print(
            "[WARN] Emotion: FER import failed "
            f"({e!r}). Install stack: pip install fer tensorflow"
        )
        return None
    try:
        return FER(mtcnn=True)
    except Exception as e:
        print(f"[WARN] Emotion: failed to load FER ({e}). Try: pip install fer tensorflow")
        return None


class _LegacyPoseWrapper:
    __slots__ = ("_pose",)

    def __init__(self, pose):
        self._pose = pose

    def process(self, rgb_frame):
        return self._pose.process(rgb_frame)

    def close(self):
        self._pose.close()


class _TaskPoseWrapper:
    """MediaPipe Tasks API (Windows wheels often omit legacy `mp.solutions`)."""

    __slots__ = ("_landmarker", "_t_ms")

    def __init__(self, landmarker):
        self._landmarker = landmarker
        self._t_ms = 0

    def process(self, rgb_frame):
        from mediapipe.tasks.python.vision.core.image import Image as MPImage
        from mediapipe.tasks.python.vision.core.image import ImageFormat

        if not rgb_frame.flags.c_contiguous:
            rgb_frame = np.ascontiguousarray(rgb_frame)
        mp_img = MPImage(image_format=ImageFormat.SRGB, data=rgb_frame)
        self._t_ms += 33
        return self._landmarker.detect_for_video(mp_img, self._t_ms)

    def close(self):
        self._landmarker.close()


def _try_create_pose_estimator():
    """MediaPipe pose: legacy `solutions` API or Tasks API (Windows 0.10+)."""
    try:
        import mediapipe as mp
    except ImportError:
        print("[WARN] Pose: 'mediapipe' not installed. Run: pip install mediapipe")
        return None

    if hasattr(mp, "solutions"):
        try:
            mp_pose = mp.solutions.pose
            pose = mp_pose.Pose(
                static_image_mode=False,
                model_complexity=0,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            return _LegacyPoseWrapper(pose)
        except Exception as e:
            print(f"[WARN] Pose: legacy MediaPipe failed ({e}).")
            return None

    try:
        from pathlib import Path
        import urllib.request

        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import pose_landmarker as plm
        from mediapipe.tasks.python.vision.core import vision_task_running_mode as vtrm

        model_dir = Path(__file__).resolve().parent / ".mediapipe_models"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "pose_landmarker_lite.task"
        url = (
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        )
        if not model_path.is_file() or model_path.stat().st_size < 1_000_000:
            print("[INFO] Pose: downloading pose_landmarker_lite.task (~5 MB, one-time)...")
            urllib.request.urlretrieve(url, str(model_path))
        options = plm.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vtrm.VisionTaskRunningMode.VIDEO,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return _TaskPoseWrapper(plm.PoseLandmarker.create_from_options(options))
    except Exception as e:
        print(f"[WARN] Pose: MediaPipe Tasks setup failed ({e}). Use --no-pose to skip.")
        return None


# ───────────────────────────────────────────────────────────────────────────────
# Emotion Detection Helper
# ───────────────────────────────────────────────────────────────────────────────

EMOTION_COLORS = {
    "happy":    (0, 220, 100),
    "sad":      (200, 80, 80),
    "angry":    (0, 60, 220),
    "surprise": (0, 200, 220),
    "fear":     (180, 0, 180),
    "disgust":  (50, 160, 50),
    "neutral":  (160, 160, 160),
}

def run_emotion_detection(frame, detector):
    """
    Detects faces and predicts emotion for each face.
    Returns list of (x, y, w, h, emotion_label, score).
    """
    results = []
    try:
        detected = detector.detect_emotions(frame)
        for face in detected:
            box = face["box"]          # [x, y, w, h]
            emotions = face["emotions"]
            top_emotion = max(emotions, key=emotions.get)
            score = emotions[top_emotion]
            results.append((box[0], box[1], box[2], box[3], top_emotion, score))
    except Exception:
        pass
    return results


def draw_emotions(frame, emotion_results):
    """Draw emotion labels and bounding boxes on frame."""
    for (x, y, w, h, emotion, score) in emotion_results:
        color = EMOTION_COLORS.get(emotion, (200, 200, 200))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"{emotion} ({score:.0%})"
        cv2.rectangle(frame, (x, y - 26), (x + len(label) * 11, y), color, -1)
        cv2.putText(frame, label, (x + 4, y - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame


# ───────────────────────────────────────────────────────────────────────────────
# Pose Estimation Helper
# ───────────────────────────────────────────────────────────────────────────────

# MediaPipe connection pairs (indices into the 33 landmarks)
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # arms
    (11, 23), (12, 24), (23, 24),                        # torso
    (23, 25), (25, 27), (24, 26), (26, 28),              # legs
    (0, 11),  (0, 12),                                    # head to shoulders
]

def draw_pose(frame, pose_results, h, w):
    """Draw skeleton keypoints and connections (legacy MediaPipe or Tasks API result)."""
    if pose_results is None:
        return frame
    pl = getattr(pose_results, "pose_landmarks", None)
    if not pl:
        return frame
    if isinstance(pl, list):
        landmarks = pl[0] if pl else None
    elif hasattr(pl, "landmark"):
        landmarks = pl.landmark
    else:
        landmarks = None
    if not landmarks:
        return frame

    def _visible(lm):
        v = getattr(lm, "visibility", None)
        return v is None or v > 0.5

    for (a, b) in POSE_CONNECTIONS:
        la, lb = landmarks[a], landmarks[b]
        if _visible(la) and _visible(lb):
            x1, y1 = int(la.x * w), int(la.y * h)
            x2, y2 = int(lb.x * w), int(lb.y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (100, 220, 255), 2)

    for lm in landmarks:
        if _visible(lm):
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 5, (255, 255, 100), -1)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 0), 1)

    return frame


# ───────────────────────────────────────────────────────────────────────────────
# Scene Description — runs in background thread (slow model, CPU)
# ───────────────────────────────────────────────────────────────────────────────

class SceneDescriber:
    """
    Wraps BLIP image-captioning model.
    Runs inference in a background thread every `interval` seconds
    so it doesn't block the video loop.
    """

    def __init__(self, interval=3.0):
        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration
            from PIL import Image
        except ImportError:
            raise ImportError(
                "Scene caption needs: pip install transformers Pillow torch"
            ) from None

        self._Image = Image
        self.interval   = interval
        self.caption    = "Loading scene model..."
        self._frame     = None
        self._lock      = threading.Lock()
        self._running   = True
        self._last_run  = 0.0

        print("[INFO] Loading BLIP scene description model (first time may take ~1 min)...")
        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.model     = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        self.model.eval()
        print("[INFO] BLIP model loaded.")

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def update_frame(self, frame):
        with self._lock:
            self._frame = frame.copy()

    def force_refresh(self):
        self._last_run = 0.0

    def get_caption(self):
        return self.caption

    def stop(self):
        self._running = False

    def _worker(self):
        import torch
        while self._running:
            now = time.time()
            if now - self._last_run < self.interval:
                time.sleep(0.1)
                continue

            with self._lock:
                frame = self._frame

            if frame is None:
                time.sleep(0.1)
                continue

            try:
                # Convert BGR → RGB → PIL
                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = self._Image.fromarray(rgb)

                inputs = self.processor(image, return_tensors="pt")
                with torch.no_grad():
                    out = self.model.generate(**inputs, max_new_tokens=40)
                caption = self.processor.decode(out[0], skip_special_tokens=True)
                self.caption = caption.capitalize()
            except Exception as e:
                self.caption = f"(caption error: {e})"

            self._last_run = time.time()


# ───────────────────────────────────────────────────────────────────────────────
# Overlay Helpers
# ───────────────────────────────────────────────────────────────────────────────

def draw_caption_bar(frame, caption):
    """Draw a semi-transparent caption bar at the bottom of the frame."""
    h, w = frame.shape[:2]
    bar_h = 36
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, caption, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
    return frame


def draw_hud(frame, fps, n_objects, n_faces, pose_active):
    """Top-left HUD showing live stats."""
    lines = [
        f"FPS: {fps:.1f}",
        f"Objects: {n_objects}",
        f"Faces/emotions: {n_faces}",
        f"Pose: {'ON' if pose_active else 'OFF'}",
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, 30 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 120), 2)
    return frame


# ───────────────────────────────────────────────────────────────────────────────
# Main Loop
# ───────────────────────────────────────────────────────────────────────────────

def run(source=0, model_path="yolov8n.pt", conf=0.4,
        use_emotion=True, use_pose=True, use_scene=True, save=False):

    # ── Load YOLOv8 ────────────────────────────────────────────────────────────
    print("[INFO] Loading YOLOv8...")
    yolo = YOLO(model_path)

    # ── Load Emotion Detector ──────────────────────────────────────────────────
    emotion_detector = None
    if use_emotion:
        print("[INFO] Loading emotion detector...")
        emotion_detector = _try_create_emotion_detector()
        if emotion_detector is not None:
            print("[INFO] Emotion detector ready.")

    # ── Load Pose Estimator ────────────────────────────────────────────────────
    pose_estimator = None
    if use_pose:
        print("[INFO] Loading MediaPipe pose estimator...")
        pose_estimator = _try_create_pose_estimator()
        if pose_estimator is not None:
            print("[INFO] Pose estimator ready.")

    # ── Load Scene Describer ───────────────────────────────────────────────────
    scene_describer = None
    if use_scene:
        try:
            scene_describer = SceneDescriber(interval=3.0)
        except ImportError as e:
            print(f"[WARN] Scene description skipped: {e}")
        except Exception as e:
            print(f"[WARN] Scene description failed to load BLIP ({e}). Use --no-scene to continue.")

    # ── Open Video ─────────────────────────────────────────────────────────────
    source = int(source) if str(source).isdigit() else source
    cap    = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {source}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter("ai_output.mp4", fourcc, 20, (w, h))

    print("\n[INFO] Running! Controls: q=quit  s=screenshot  d=refresh caption\n")

    prev_time   = time.time()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        # ── 1. YOLO Detection ──────────────────────────────────────────────────
        yolo_results = yolo(frame, conf=conf, verbose=False)
        annotated    = yolo_results[0].plot()
        n_objects    = len(yolo_results[0].boxes)

        # ── 2. Emotion Detection ───────────────────────────────────────────────
        n_faces = 0
        if emotion_detector is not None:
            emotion_results = run_emotion_detection(frame, emotion_detector)
            n_faces         = len(emotion_results)
            annotated       = draw_emotions(annotated, emotion_results)

        # ── 3. Pose Estimation ─────────────────────────────────────────────────
        if pose_estimator is not None:
            rgb_frame  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pose_out   = pose_estimator.process(rgb_frame)
            annotated  = draw_pose(annotated, pose_out, h, w)

        # ── 4. Scene Description (background) ─────────────────────────────────
        if scene_describer is not None:
            scene_describer.update_frame(frame)
            caption   = scene_describer.get_caption()
            annotated = draw_caption_bar(annotated, caption)

        # ── 5. HUD ─────────────────────────────────────────────────────────────
        cur_time  = time.time()
        fps       = 1.0 / max(cur_time - prev_time, 1e-6)
        prev_time = cur_time
        annotated = draw_hud(annotated, fps, n_objects, n_faces,
                             pose_estimator is not None)

        # ── 6. Display ─────────────────────────────────────────────────────────
        cv2.imshow("AI Detection  (q=quit  s=screenshot  d=caption refresh)", annotated)

        if writer:
            writer.write(annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            fname = f"ai_screenshot_{frame_count}.jpg"
            cv2.imwrite(fname, annotated)
            print(f"[INFO] Screenshot saved: {fname}")
        elif key == ord("d") and scene_describer:
            scene_describer.force_refresh()
            print("[INFO] Caption refresh triggered.")

    # ── Cleanup ─────────────────────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    if scene_describer:
        scene_describer.stop()
    if pose_estimator:
        pose_estimator.close()
    cv2.destroyAllWindows()
    print(f"[INFO] Done. {frame_count} frames processed.")


# ── CLI ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI-Powered Object Detection")
    parser.add_argument("--source",     default="0",          help="Webcam index or video path")
    parser.add_argument("--model",      default="yolov8n.pt", help="YOLO weights")
    parser.add_argument("--conf",       type=float, default=0.4)
    parser.add_argument("--no-emotion", action="store_true",  help="Disable emotion detection")
    parser.add_argument("--no-pose",    action="store_true",  help="Disable pose estimation")
    parser.add_argument("--no-scene",   action="store_true",  help="Disable scene description")
    parser.add_argument("--save",       action="store_true",  help="Save output video")
    args = parser.parse_args()

    run(
        source      = args.source,
        model_path  = args.model,
        conf        = args.conf,
        use_emotion = not args.no_emotion,
        use_pose    = not args.no_pose,
        use_scene   = not args.no_scene,
        save        = args.save,
    )