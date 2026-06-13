"""Court detection service — YOLO11-pose keypoint model + homography.

Uses: runs/court_kp_v6_merged/weights/best.pt  (22-keypoint v6_merged schema)
Input: temporal-median frame from video (removes players)
Output: 22 keypoints + homography (pixel → court meters) + reprojection error

Coordinate convention (same as Phase 0 court_calibration.py):
  X = across court  (0 → 6.10 m, left → right from camera)
  Y = along court   (0 → 13.40 m, near baseline → far baseline)
  Net at Y = 6.70 m
"""
import numpy as np
from models.schemas import CourtDetectionResult, CourtKeypoint

# ── 22-keypoint schema — index order matches YOLO keypoint output (v6_merged) ──
# far baseline → long_far → short_far → net → short_near → long_near → near baseline
# Entries idx 22-31 are manual-annotation-only (not predicted by YOLO).
KEYPOINT_SCHEMA = [
    {"idx":  0, "id": "far_left",              "court": [0.00,  13.40], "group": "baseline_far"},
    {"idx":  1, "id": "far_singles_l",         "court": [0.46,  13.40], "group": "baseline_far"},
    {"idx":  2, "id": "far_center",            "court": [3.05,  13.40], "group": "baseline_far"},
    {"idx":  3, "id": "far_singles_r",         "court": [5.64,  13.40], "group": "baseline_far"},
    {"idx":  4, "id": "far_right",             "court": [6.10,  13.40], "group": "baseline_far"},
    {"idx":  5, "id": "long_far_left",         "court": [0.00,  12.64], "group": "service_far_long"},
    {"idx":  6, "id": "long_far_right",        "court": [6.10,  12.64], "group": "service_far_long"},
    {"idx":  7, "id": "short_far_left",        "court": [0.00,   8.68], "group": "service_far"},
    {"idx":  8, "id": "short_far_center",      "court": [3.05,   8.68], "group": "service_far"},
    {"idx":  9, "id": "short_far_right",       "court": [6.10,   8.68], "group": "service_far"},
    {"idx": 10, "id": "net_pole_left",         "court": [0.00,   6.70], "group": "net"},
    {"idx": 11, "id": "net_pole_right",        "court": [6.10,   6.70], "group": "net"},
    {"idx": 12, "id": "short_near_left",       "court": [0.00,   4.72], "group": "service_near"},
    {"idx": 13, "id": "short_near_center",     "court": [3.05,   4.72], "group": "service_near"},
    {"idx": 14, "id": "short_near_right",      "court": [6.10,   4.72], "group": "service_near"},
    {"idx": 15, "id": "long_near_left",        "court": [0.00,   0.76], "group": "service_near_long"},
    {"idx": 16, "id": "long_near_right",       "court": [6.10,   0.76], "group": "service_near_long"},
    {"idx": 17, "id": "near_left",             "court": [0.00,   0.00], "group": "baseline_near"},
    {"idx": 18, "id": "near_singles_l",        "court": [0.46,   0.00], "group": "baseline_near"},
    {"idx": 19, "id": "near_center",           "court": [3.05,   0.00], "group": "baseline_near"},
    {"idx": 20, "id": "near_singles_r",        "court": [5.64,   0.00], "group": "baseline_near"},
    {"idx": 21, "id": "near_right",            "court": [6.10,   0.00], "group": "baseline_near"},
    # ── Manual-annotation-only (not predicted by YOLO, idx ≥ 22) ─────────────
    {"idx": 22, "id": "long_near_center",      "court": [3.05,   0.76], "group": "service_near_long"},
    {"idx": 23, "id": "long_near_singles_l",   "court": [0.46,   0.76], "group": "service_near_long"},
    {"idx": 24, "id": "long_near_singles_r",   "court": [5.64,   0.76], "group": "service_near_long"},
    {"idx": 25, "id": "short_near_singles_l",  "court": [0.46,   4.72], "group": "service_near"},
    {"idx": 26, "id": "short_near_singles_r",  "court": [5.64,   4.72], "group": "service_near"},
    {"idx": 27, "id": "short_far_singles_l",   "court": [0.46,   8.68], "group": "service_far"},
    {"idx": 28, "id": "short_far_singles_r",   "court": [5.64,   8.68], "group": "service_far"},
    {"idx": 29, "id": "long_far_center",       "court": [3.05,  12.64], "group": "service_far_long"},
    {"idx": 30, "id": "long_far_singles_l",    "court": [0.46,  12.64], "group": "service_far_long"},
    {"idx": 31, "id": "long_far_singles_r",    "court": [5.64,  12.64], "group": "service_far_long"},
]

# Lookup: point_id → [court_x, court_y]
COURT_POINTS = {s["id"]: s["court"] for s in KEYPOINT_SCHEMA}

# Mirror pairs: (right-side name, left-side name)
# court_x_mirrored = 6.10 - court_x_original (symmetric about centre line)
# Stored as tuples so _complete_with_mirrors() can fill in EITHER direction.
_MIRROR_PAIRS = [
    ("far_right",        "far_left"),
    ("far_singles_r",    "far_singles_l"),
    ("long_far_right",   "long_far_left"),
    ("short_far_right",  "short_far_left"),
    ("net_pole_right",   "net_pole_left"),
    ("short_near_right", "short_near_left"),
    ("long_near_right",  "long_near_left"),
    ("near_right",       "near_left"),
    ("near_singles_r",   "near_singles_l"),
]


def _get_median_frame(video_path: str, n_avg: int = 30):
    """Build a temporal-median frame to remove moving players."""
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    start = int(2.0 * fps)  # skip opening 2 s
    indices = np.linspace(start, total - 1, n_avg, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, f = cap.read()
        if ret:
            frames.append(f)
    cap.release()
    if not frames:
        raise RuntimeError("Could not read any frames from video")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def _complete_with_mirrors(pixel_points: dict) -> dict:
    """
    For each missing left-side keypoint whose right-side mirror IS detected:
      1. Compute an initial homography from the detected points.
      2. Project the mirrored court coordinate through H_court→pixel.
      3. Add the result as a synthetic pixel position.
    Requires ≥4 detected points for the initial homography.
    """
    import cv2
    if len(pixel_points) < 4:
        return pixel_points

    src, dst = [], []
    for pid, px in pixel_points.items():
        if pid in COURT_POINTS:
            src.append(px)
            dst.append(COURT_POINTS[pid])

    H_p2c, _ = cv2.findHomography(
        np.array(src, dtype=np.float64),
        np.array(dst, dtype=np.float64),
        cv2.RANSAC, 5.0,
    )
    if H_p2c is None:
        return pixel_points

    H_c2p = np.linalg.inv(H_p2c)
    augmented = dict(pixel_points)
    for right_name, left_name in _MIRROR_PAIRS:
        r_present = right_name in augmented
        l_present = left_name in augmented
        if r_present == l_present:
            continue  # both present or both missing — nothing to do
        # Fill whichever side is missing
        missing, target_id = (left_name, left_name) if r_present else (right_name, right_name)
        cx, cy = COURT_POINTS[target_id]
        pt_h = np.array([cx, cy, 1.0], dtype=np.float64)
        px_h = H_c2p @ pt_h
        px_h /= px_h[2]
        if px_h[0] > 0 and px_h[1] > 0:
            augmented[missing] = [round(float(px_h[0])), round(float(px_h[1]))]
    return augmented


def _compute_bbox_from_homography(
    H_p2c: np.ndarray, img_h: int, img_w: int, margin_frac: float = 0.02
) -> list[float]:
    """
    Derive the court bounding box from the homography rather than the YOLO object box.
    Projects the 4 court corners [[0,0],[6.10,0],[6.10,13.40],[0,13.40]] (meters) through
    H_c2p = inv(H_p2c) into pixel space, takes min/max, adds a small margin, and clips to
    frame bounds.  Works even when some corners are off-screen — the homography extrapolates.

    Returns [x1, y1, x2, y2] in pixels (floats, not normalised).
    """
    import cv2

    H_c2p = np.linalg.inv(np.asarray(H_p2c, dtype=np.float64))
    corners_m = np.array(
        [[0.0, 0.0], [6.10, 0.0], [6.10, 13.40], [0.0, 13.40]], dtype=np.float64
    )
    projected = cv2.perspectiveTransform(corners_m.reshape(-1, 1, 2), H_c2p).reshape(-1, 2)

    x1, y1 = float(projected[:, 0].min()), float(projected[:, 1].min())
    x2, y2 = float(projected[:, 0].max()), float(projected[:, 1].max())

    mx = (x2 - x1) * margin_frac
    my = (y2 - y1) * margin_frac
    x1 -= mx; y1 -= my; x2 += mx; y2 += my

    x1 = max(0.0, x1);          y1 = max(0.0, y1)
    x2 = min(float(img_w - 1), x2); y2 = min(float(img_h - 1), y2)

    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


async def detect_court(
    video_path: str,
    model_path: str,
    frame_save_path: str | None = None,
) -> CourtDetectionResult:
    """
    Run YOLO11-pose on a temporal-median frame → 22 keypoints + homography.

    Detection logic (matches proven exp002 auto_court_detect.py):
    - Temporal median removes players from the frame
    - conf=0.01 for YOLO box detection; keypoints filtered at conf > 0.3
    - Largest bounding box area = near court (dominant in end-view cameras)
    - Mirror-completion fills missing left-side points from right-side mirrors
    - RANSAC threshold 0.3 m (one court-line width) in court-meter space

    If frame_save_path is given, the temporal-median frame is saved there as JPEG
    for use as training data when the user later corrects the keypoints.
    """
    import cv2
    from ultralytics import YOLO

    frame = _get_median_frame(video_path)

    if frame_save_path:
        cv2.imwrite(frame_save_path, frame)

    model = YOLO(model_path)
    results = model(frame, verbose=False, conf=0.01)[0]

    # {point_id: (x, y, conf)}  — populated from YOLO + mirror completion
    keypoints_raw: dict[str, tuple[float, float, float]] = {}
    bbox = None

    if results.keypoints is not None and results.boxes is not None and len(results.boxes) > 0:
        boxes = results.boxes
        # Pick largest bbox = near court (end-view camera: near court fills the frame)
        areas = [
            float((b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1]))
            for b in boxes
        ]
        best_idx = int(np.argmax(areas))
        kp_data = results.keypoints.data[best_idx].cpu().numpy()  # (22, 3)

        CONF_THRESH = 0.3
        pixel_points: dict[str, list] = {}
        for i, schema_entry in enumerate(KEYPOINT_SCHEMA):
            if i >= len(kp_data):
                break
            x, y, conf = kp_data[i]
            keypoints_raw[schema_entry["id"]] = (float(x), float(y), float(conf))
            if conf > CONF_THRESH and x > 0 and y > 0:
                pixel_points[schema_entry["id"]] = [round(float(x)), round(float(y))]

        # Mirror-complete missing left-side points
        pixel_points = _complete_with_mirrors(pixel_points)

        # Add mirror-completed points with conf=0.0 (synthetic, not from YOLO)
        for pid, px in pixel_points.items():
            if pid not in keypoints_raw:
                keypoints_raw[pid] = (float(px[0]), float(px[1]), 0.0)

    # Build CourtKeypoint list in KEYPOINT_SCHEMA order (22 entries, zeros for undetected)
    keypoints = []
    for schema_entry in KEYPOINT_SCHEMA:
        pid = schema_entry["id"]
        x, y, conf = keypoints_raw.get(pid, (0.0, 0.0, 0.0))
        keypoints.append(CourtKeypoint(
            x=x, y=y,
            confidence=conf,
            group=schema_entry["group"],
            label=pid,
        ))

    homography_list, reproj_err = compute_homography(keypoints)

    # Derive bbox from homography (court corners → pixel space), not from the YOLO object box.
    bbox = None
    if homography_list is not None:
        bbox = _compute_bbox_from_homography(
            np.asarray(homography_list), frame.shape[0], frame.shape[1]
        )

    return CourtDetectionResult(
        keypoints=keypoints,
        homography=homography_list,
        reprojection_error_m=reproj_err,
        bbox=bbox,
        auto_detected=True,
    )


def compute_homography(
    keypoints: list[CourtKeypoint],
) -> tuple[list[list[float]] | None, float | None]:
    """
    Compute homography from image keypoints to court coordinates (meters).

    - Matches by keypoint label (identity), not by list index.
    - RANSAC threshold: 0.3 m (one court-line width) in court-meter space.
    - Reprojection error computed on RANSAC inliers only, in meters.
    - Returns (H_pixel_to_court as nested list, mean inlier error in meters).
    """
    import cv2

    img_pts, court_pts = [], []
    for kp in keypoints:
        if kp.confidence > 0.3 and kp.label in COURT_POINTS and kp.x > 0 and kp.y > 0:
            img_pts.append([kp.x, kp.y])
            court_pts.append(COURT_POINTS[kp.label])

    if len(img_pts) < 4:
        return None, None

    src = np.float64(img_pts)
    dst = np.float64(court_pts)

    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 0.3)
    if H is None:
        return None, None

    projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(projected - dst, axis=1)
    inlier_mask = mask.ravel().astype(bool) if mask is not None else np.ones(len(src), bool)
    mean_error = float(np.mean(errors[inlier_mask])) if inlier_mask.any() else float("inf")

    return H.tolist(), round(mean_error, 4)
