"""
run_shuttle.py — CLI wrapper around ShuttleDetector for pipeline use.

Runs TrackNetV3 + InpaintNet on a video, applies court X-bounds and
(optionally) player proximity filters, and saves a filtered CSV.

Output CSV columns: Frame,Visibility,X,Y
  Visibility=1 → shuttle detected at (X, Y) in original video pixels
  Visibility=0 → not detected

Usage:
    conda run -n vjepa2 python phase2/run_shuttle.py \
        --video  <path/to/video.mp4>         \
        --court  <path/to/court_config.json> \
        --output <path/to/shuttle_filtered.csv> \
        [--tracks <path/to/tracks_players.json>]
"""

import argparse
import sys
from pathlib import Path

# Resolve repo/ckpt paths relative to this script's location
_PHASE2 = Path(__file__).resolve().parent
TRACKNET_REPO  = str(_PHASE2 / "TrackNetV3")
TRACKNET_CKPT  = str(_PHASE2 / "TrackNetV3" / "ckpts" / "TrackNet_best.pt")
INPAINTNET_CKPT = str(_PHASE2 / "TrackNetV3" / "ckpts" / "InpaintNet_best.pt")

sys.path.insert(0, str(_PHASE2))


def main():
    ap = argparse.ArgumentParser(description="TrackNetV3 shuttle detection wrapper")
    ap.add_argument("--video",   required=True, help="Input video path")
    ap.add_argument("--court",   required=True, help="court_config.json path")
    ap.add_argument("--output",  required=True, help="Output filtered CSV path")
    ap.add_argument("--tracks",  default=None,  help="tracks_players.json for player proximity filter (optional)")
    args = ap.parse_args()

    video_path  = Path(args.video).resolve()
    court_path  = Path(args.court).resolve()
    output_path = Path(args.output).resolve()

    if not video_path.exists():
        print(f"[run_shuttle] ERROR: video not found: {video_path}", flush=True)
        sys.exit(1)
    if not court_path.exists():
        print(f"[run_shuttle] ERROR: court config not found: {court_path}", flush=True)
        sys.exit(1)
    if not Path(TRACKNET_CKPT).exists():
        print(f"[run_shuttle] ERROR: TrackNet ckpt not found: {TRACKNET_CKPT}", flush=True)
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    from shuttle_detector import ShuttleDetector

    detector = ShuttleDetector(
        court_config_path=str(court_path),
        tracknet_repo=TRACKNET_REPO,
        tracknet_ckpt=TRACKNET_CKPT,
        inpaintnet_ckpt=INPAINTNET_CKPT,
    )

    detections = detector.detect_video(
        video_path=str(video_path),
        tracks_path=args.tracks,
        save_csv=str(output_path),
    )

    visible = sum(1 for d in detections if d.position is not None)
    print(f"[run_shuttle] Done — {visible}/{len(detections)} frames with shuttle detected", flush=True)
    print(f"[run_shuttle] CSV saved → {output_path}", flush=True)


if __name__ == "__main__":
    main()
