# Task: Fix court_detection.py — port the WORKING logic from auto_court_detect.py

## Context
The webapp's `court_detection.py` has broken keypoint→court coordinate mapping (dummy `i // 5` grouping, generic `kp_0` labels, wrong coordinate axes, broken homography). But **exp002 already solved this** — `auto_court_detect.py` has the correct 22-keypoint schema, court coordinates, mirror-pair completion, and 0.3m RANSAC that gives 0.053m reprojection error. We just need to port that working logic into the webapp.

## Step 1: Read the working exp002 code

```bash
find ~/vjepa2/prolens/ -name "auto_court_detect*" -type f
# Read it fully — especially:
#   - The 22-keypoint ordered list (names + court [x,y] in meters)
#   - _MIRROR_PAIRS dict
#   - complete_with_mirrors() function
#   - compute_homography() with 0.3m RANSAC
#   - Coordinate convention (X = across court 0→6.10, Y = along court 0→13.40)
```

## Step 2: Port into court_detection.py

File: `~/vjepa2/prolens/court_detection.py`

Replace these **broken** things with **working** exp002 equivalents:

| Broken (current court_detection.py) | Fix (from auto_court_detect.py) |
|---|---|
| `COURT_REAL_POINTS` — wrong names, swapped X/Y, only ~10 entries | The ordered 22-keypoint schema with correct court [x,y] |
| `KEYPOINT_GROUPS` — 7 generic groups | Proper group per keypoint from schema |
| `group_idx = i // 5` | `KEYPOINT_SCHEMA[i]["group"]` |
| `label=f"kp_{i}"` | `KEYPOINT_SCHEMA[i]["id"]` |
| `compute_homography()` matching by dict insertion order | exp002's homography: match by keypoint identity, 0.3m RANSAC, mirror completion |
| RANSAC threshold 5.0 (accepts everything) | 0.3m (one line width) |

## Step 3: Keep the webapp interface

`court_detection.py` uses `async def detect_court()` returning `CourtDetectionResult` with `CourtKeypoint` objects (from `models.schemas`). Keep that interface intact — only fix the internals.

## Step 4: Validate

```bash
cd ~/vjepa2/prolens
python -c "
from court_detection import detect_court, KEYPOINT_SCHEMA
import asyncio, glob

print(f'Schema: {len(KEYPOINT_SCHEMA)} keypoints')
for kp in KEYPOINT_SCHEMA:
    print(f'  idx={kp[\"idx\"]:2d}  {kp[\"id\"]:25s}  court={kp[\"court\"]}')

vids = glob.glob('*.mp4') + glob.glob('videos/*.mp4')
if vids:
    result = asyncio.run(detect_court(vids[0], 'runs/court_kp_v6_merged/weights/best.pt'))
    high = [kp for kp in result.keypoints if kp.confidence > 0.5]
    print(f'Detected {len(high)} high-conf keypoints')
    for kp in high:
        print(f'  {kp.label}: ({kp.x:.1f}, {kp.y:.1f}) conf={kp.confidence:.2f}')
    print(f'Reprojection error: {result.reprojection_error_m}m')
"
```

Target: ~0.05m reprojection error (matching exp002's proven result).

## Key principle
Don't reinvent. `auto_court_detect.py` is the source of truth — copy its schema, coordinates, mirror logic, and homography. Just wrap it in the webapp's async/Pydantic interface.
