"""
Live camera pipeline: YOLOv8 people/object detection plus optional modules.

  - Restricted zone    alert when a tracked person enters a marked area
  - Privacy mode       hide faces on screen, in recordings and in alert snapshots
  - Emotion detection  label each face
  - Pose estimation    draw a body skeleton
  - Scene description  caption the scene in words

Usage:
    python ai_detect.py                                  # webcam, all AI modules
    python ai_detect.py --source video.mp4
    python ai_detect.py --openvino                       # faster on Intel CPUs
    python ai_detect.py --no-emotion --no-pose --no-scene
    python ai_detect.py --blur-faces --zone "0.5,0 1,0 1,1 0.5,1"   # right half

Controls while running:
    q  - quit
    s  - save screenshot
    d  - refresh the scene description now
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

from emotion import create_emotion_detector, draw_emotions, run_emotion_detection
from models import load_yolo
from privacy import FaceFinder, hide_regions, private_regions
from zones import AlertLog, Zone, ZoneMonitor

PERSON = 0  # COCO class id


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

class Stage:
    """
    Runs one slow model, either inline or in its own thread.

    In the background it always works on the newest frame and drops any it was
    too busy for, so a slow model lowers its own update rate and not the video's.
    """

    def __init__(self, fn, initial=None, background=True):
        self._fn = fn
        self.result = initial
        self._frame = None
        self._stopping = False
        self._ready = threading.Condition()
        self._thread = None
        if background:
            self._thread = threading.Thread(target=self._work, daemon=True)
            self._thread.start()

    def submit(self, frame):
        if self._thread is None:
            self.result = self._fn(frame)
            return
        with self._ready:
            self._frame = frame
            self._ready.notify()

    def _work(self):
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._stopping or self._frame is not None)
                if self._stopping:
                    return
                frame, self._frame = self._frame, None
            self.result = self._fn(frame)

    def close(self):
        if self._thread is not None:
            with self._ready:
                self._stopping = True
                self._ready.notify()
            self._thread.join(timeout=10)


def people_in(result):
    """Return (track_id, (x1, y1, x2, y2)) for each person. Untracked ids are None."""
    people = []
    for box in result.boxes:
        if int(box.cls[0]) == PERSON:
            track_id = None if box.id is None else int(box.id[0])
            people.append((track_id, tuple(box.xyxy[0].tolist())))
    return people


def run(source=0, model_path="yolov8n.pt", conf=0.4,
        use_emotion=True, use_pose=True, use_scene=True, save=False,
        every=1, display=True, max_frames=None, background=True,
        backend="pytorch", blur_faces=False, zone=None, alert_dir="alerts",
        output="ai_output.mp4"):
    """
    Run the pipeline until the source ends, 'q' is pressed or max_frames is hit.

    YOLO runs on every frame. Emotion and pose are offered every `every`-th frame
    and, by default, run in background threads; their latest results are drawn
    on each frame. Returns the average FPS, not counting the first frame because
    models warm up on it.
    """
    if every < 1:
        raise ValueError("every must be at least 1")

    print("[INFO] Loading YOLOv8...")
    yolo = load_yolo(model_path, backend)

    # If faces must be hidden but cannot be found, this raises instead of
    # carrying on with faces visible.
    face_finder = FaceFinder() if blur_faces else None

    monitor = ZoneMonitor(zone) if zone else None
    alerts  = AlertLog(alert_dir) if zone else None

    emotion_stage = None
    if use_emotion:
        print("[INFO] Loading emotion detector...")
        detector = create_emotion_detector()
        if detector is not None:
            emotion_stage = Stage(lambda f: run_emotion_detection(f, detector), [], background)
            print("[INFO] Emotion detector ready.")

    pose_stage = pose_estimator = None
    if use_pose:
        print("[INFO] Loading MediaPipe pose estimator...")
        pose_estimator = _try_create_pose_estimator()
        if pose_estimator is not None:
            pose_stage = Stage(
                lambda f: pose_estimator.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)),
                None, background)
            print("[INFO] Pose estimator ready.")

    scene_describer = None
    if use_scene:
        try:
            scene_describer = SceneDescriber(interval=3.0)
        except ImportError as e:
            print(f"[WARN] Scene description skipped: {e}")
        except Exception as e:
            print(f"[WARN] Scene description failed to load BLIP ({e}). Use --no-scene to continue.")

    source = int(source) if str(source).isdigit() else source
    cap    = cv2.VideoCapture(source)
    writer = None
    frame_count = 0
    first_done = prev_time = None

    try:
        if not cap.isOpened():
            print(f"[ERROR] Cannot open: {source}")
            return 0.0

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if save:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output, fourcc, 20, (w, h))

        print("\n[INFO] Running! Controls: q=quit  s=screenshot  d=refresh caption\n")

        while max_frames is None or frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            offer_frame = frame_count % every == 0
            frame_count += 1

            # 1. Detect objects. Tracking gives each person a stable id.
            if monitor:
                result = yolo.track(frame, persist=True, conf=conf, verbose=False)[0]
            else:
                result = yolo(frame, conf=conf, verbose=False)[0]
            people = people_in(result) if monitor or face_finder else []

            # 2. Hide faces first, so nothing below can show or save them.
            visible = frame
            if face_finder:
                visible = hide_regions(
                    frame, private_regions(frame, [box for _, box in people], face_finder))
            annotated = result.plot(img=visible.copy())

            # 3. Emotion and pose
            if emotion_stage:
                if offer_frame:
                    emotion_stage.submit(frame)
                if emotion_stage.result is None:
                    print("[WARN] Emotion detection failed (see error above); turning it off.")
                    emotion_stage.close()
                    emotion_stage = None
                else:
                    annotated = draw_emotions(annotated, emotion_stage.result)
            n_faces = len(emotion_stage.result or []) if emotion_stage else 0
            if pose_stage:
                if offer_frame:
                    pose_stage.submit(frame)
                annotated = draw_pose(annotated, pose_stage.result, h, w)

            # 4. Scene description
            if scene_describer is not None:
                scene_describer.update_frame(frame)
                annotated = draw_caption_bar(annotated, scene_describer.get_caption())

            # 5. Zone and stats
            entered = []
            if monitor:
                tracked = [(i, box) for i, box in people if i is not None]
                entered = monitor.update(tracked, w, h, time.monotonic())
                annotated = zone.draw(annotated, monitor.occupied)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6) if prev_time else 0.0
            prev_time = now
            if first_done is None:
                first_done = now
            annotated = draw_hud(annotated, fps, len(result.boxes), n_faces,
                                 pose_stage is not None)

            for track_id in entered:
                event = alerts.write(track_id, annotated)
                print(f"[ALERT] Person {track_id} entered the zone at {event['time']}")

            if writer:
                writer.write(annotated)
            if not display:
                continue

            cv2.imshow("AI Detection  (q=quit  s=screenshot  d=caption refresh)", annotated)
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
    finally:
        cap.release()
        if writer:
            writer.release()
        if scene_describer:
            scene_describer.stop()
        for stage in (emotion_stage, pose_stage):
            if stage:
                stage.close()
        if pose_estimator:
            pose_estimator.close()
        if display:
            cv2.destroyAllWindows()

    elapsed = prev_time - first_done if frame_count > 1 else 0.0
    avg_fps = (frame_count - 1) / elapsed if elapsed > 0 else 0.0
    print(f"[INFO] Done. {frame_count} frames, average {avg_fps:.2f} FPS.")
    return avg_fps


def _zone_arg(text):
    try:
        return Zone.parse(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


# ── CLI ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live camera pipeline")
    parser.add_argument("--source",     default="0",          help="Webcam index or video path")
    parser.add_argument("--model",      default="yolov8n.pt", help="YOLO weights (trusted files only)")
    parser.add_argument("--conf",       type=float, default=0.4)
    parser.add_argument("--openvino",   action="store_true",  help="Run YOLO with OpenVINO")
    parser.add_argument("--blur-faces", action="store_true",  help="Hide faces everywhere")
    parser.add_argument("--zone",       type=_zone_arg, metavar="POINTS",
                        help='Restricted area as fractions of the frame, e.g. "0.5,0 1,0 1,1 0.5,1"')
    parser.add_argument("--alert-dir",  default="alerts",     help="Where zone alerts are saved")
    parser.add_argument("--no-emotion", action="store_true",  help="Disable emotion detection")
    parser.add_argument("--no-pose",    action="store_true",  help="Disable pose estimation")
    parser.add_argument("--no-scene",   action="store_true",  help="Disable scene description")
    parser.add_argument("--save",       action="store_true",  help="Save the annotated video")
    parser.add_argument("--every",      type=int, default=1, metavar="N",
                        help="Offer every Nth frame to emotion and pose (default: 1)")
    parser.add_argument("--no-threads", action="store_true",
                        help="Run emotion and pose inline instead of in background threads")
    parser.add_argument("--no-display", action="store_true",  help="Do not open a window")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many frames")
    args = parser.parse_args()
    if args.every < 1:
        parser.error("--every must be at least 1")

    run(
        source      = args.source,
        model_path  = args.model,
        conf        = args.conf,
        use_emotion = not args.no_emotion,
        use_pose    = not args.no_pose,
        use_scene   = not args.no_scene,
        save        = args.save,
        every       = args.every,
        display     = not args.no_display,
        max_frames  = args.max_frames,
        background  = not args.no_threads,
        backend     = "openvino" if args.openvino else "pytorch",
        blur_faces  = args.blur_faces,
        zone        = args.zone,
        alert_dir   = args.alert_dir,
    )
