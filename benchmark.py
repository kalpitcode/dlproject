"""
Speed test: compare pipeline settings on the same video.

The settings take turns over several rounds, because a laptop's speed drifts as
it heats up; running each one in a single block would favour the first.

Usage:
    python benchmark.py --source video.mp4
"""

import argparse
import statistics

from ai_detect import run

SETTINGS = {
    "Baseline (PyTorch, no threads)": dict(backend="pytorch", background=False),
    "Background threads":             dict(backend="pytorch", background=True),
    "OpenVINO":                       dict(backend="openvino", background=False),
    "OpenVINO + background threads":  dict(backend="openvino", background=True),
}


def main():
    parser = argparse.ArgumentParser(description="Compare pipeline speed settings")
    parser.add_argument("--source", required=True, help="Video file")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    fps = {name: [] for name in SETTINGS}
    for r in range(args.rounds):
        order = list(SETTINGS) if r % 2 == 0 else list(reversed(SETTINGS))
        for name in order:
            fps[name].append(run(source=args.source, use_scene=False, display=False,
                                 max_frames=args.frames, **SETTINGS[name]))

    base = statistics.median(next(iter(fps.values())))
    print(f"\nYOLO + emotion + pose, {args.frames} frames, {args.rounds} rounds\n")
    print("| Setting | Median FPS | Range | Speed-up |")
    print("|---|---|---|---|")
    for name, runs in fps.items():
        mid = statistics.median(runs)
        print(f"| {name} | {mid:.1f} | {min(runs):.1f}-{max(runs):.1f} | {mid / base:.1f}x |")


if __name__ == "__main__":
    main()
