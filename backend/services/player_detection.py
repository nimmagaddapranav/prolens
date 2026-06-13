"""Player detection service — RT-DETR person detection + court position."""
import cv2
import numpy as np
from pathlib import Path
from models.schemas import DetectedPlayer


async def detect_initial_players(
    video_path: str,
    homography: list[list[float]] | None,
    upload_dir: Path,
) -> list[DetectedPlayer]:
    """
    Sample 5 frames across the first 10 seconds, collect all person detections,
    then return the best near-court and best far-court player independently.
    This handles frame-0 occlusion and low-confidence far players.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 5 frames spread over first ~10s (or whole video if shorter)
    sample_end = min(total - 1, int(fps * 10))
    sample_indices = [int(sample_end * i / 4) for i in range(5)]

    frames = []
    for fi in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()

    if not frames:
        return []

    h, w = frames[0].shape[:2]

    try:
        from ultralytics import YOLO
        model = YOLO("rtdetr-l.pt")
    except ImportError:
        return _placeholder_players(h, w, upload_dir)

    # Collect all person detections across sampled frames (low conf to catch far player)
    all_boxes: list[tuple[float, float, float, float, float, object]] = []  # x1,y1,x2,y2,conf,frame
    for frame in frames:
        results = model(frame, classes=[0], conf=0.15, verbose=False)[0]
        if results.boxes is not None and len(results.boxes) > 0:
            for box, conf in zip(results.boxes.xyxy.cpu().numpy(),
                                 results.boxes.conf.cpu().numpy()):
                all_boxes.append((*box.tolist(), float(conf), frame))

    if not all_boxes:
        return _placeholder_players(h, w, upload_dir)

    # Pick best detection per court half using foot_y as initial split
    near_best = max((b for b in all_boxes if b[3] > h / 2), key=lambda b: b[4], default=None)
    far_best  = max((b for b in all_boxes if b[3] <= h / 2), key=lambda b: b[4], default=None)

    # If homography available, reclassify by real court meters (more accurate)
    if homography is not None:
        H = np.array(homography)
        reclassified_near, reclassified_far = None, None
        for b in all_boxes:
            x1, y1, x2, y2, conf, _ = b
            foot_pt = np.array([[(x1 + x2) / 2, y2]], dtype=np.float32).reshape(-1, 1, 2)
            court_y = cv2.perspectiveTransform(foot_pt, H)[0, 0, 0]
            if court_y < 6.7:
                if reclassified_near is None or conf > reclassified_near[4]:
                    reclassified_near = b
            else:
                if reclassified_far is None or conf > reclassified_far[4]:
                    reclassified_far = b
        near_best = reclassified_near or near_best
        far_best  = reclassified_far  or far_best

    thumb_dir = upload_dir / "player_thumbs"
    thumb_dir.mkdir(exist_ok=True)

    players = []
    for rank, (court_pos, best) in enumerate([("near", near_best), ("far", far_best)]):
        if best is None:
            continue
        x1, y1, x2, y2, _, src_frame = best
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        thumb = src_frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        thumb_path = thumb_dir / f"player_{rank}.jpg"
        if thumb.size > 0:
            cv2.imwrite(str(thumb_path), thumb)
        players.append(DetectedPlayer(
            track_id=rank,
            bbox=[x1, y1, x2, y2],
            court_position=court_pos,
            thumbnail_url=f"/api/upload/{upload_dir.name}/player_thumbs/player_{rank}.jpg",
        ))

    if len(players) < 2:
        players = _placeholder_players(h, w, upload_dir)

    return players


def _placeholder_players(h: int, w: int, upload_dir: Path) -> list[DetectedPlayer]:
    """Fallback when detection fails — let user position manually."""
    return [
        DetectedPlayer(track_id=0, bbox=[w*0.3, h*0.6, w*0.5, h*0.9],
                        court_position="near"),
        DetectedPlayer(track_id=1, bbox=[w*0.4, h*0.1, w*0.6, h*0.4],
                        court_position="far"),
    ]
