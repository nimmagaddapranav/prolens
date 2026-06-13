"""
fuse_results.py — Merge rule-based and AI detections into final match analysis.

RALLY FUSION (3 parallel tracks → Union-Find clustering, IoU ≥ 0.3):
  Track 1 phase2_rule  + Track 2 phase4a_vjepa2 + Track 3 mstcn_track
  - All 3 agree   → all_confirmed (highest confidence)
  - Any 2 agree   → confirmed
  - Only 1 detects → probable_{source}

SHOT FUSION:
  Rule-based (Phase 3) shots are the detection baseline.
  MS-TCN track shots confirm or add shots (preferred AI second source).
  V-JEPA Phase 4B shots are a further fallback.
  - Both detect within tolerance → CONFIRMED shot
  - Only one detects → single_source shot

SHOT CLASSIFICATION (priority order per shot):
  1st: MS-TCN track S3 → classification.shot_type  (12 classes, preferred)
  2nd: V-JEPA 4C       → classification.shot_type  (fallback if MS-TCN absent)
  V-JEPA 4C always provides: technique, direction, width, court_side

Usage:
    # Full fusion (all sources available)
    python fuse_results.py \
        --rule-rallies ../../phase2/output/IMG_3525_rallies.json \
        --ai-rallies ../phase4/phase4a_rally_detection/rallies_ai.json \
        --rule-shots ../../phase3/output/IMG_3525_shots.json \
        --mstcn-shots results/{job_id}/mstcn_track/{stem}_mstcn_shots.json \
        --vjepa-classification ../../videoPreprocessor/match_analysis.json \
        --ground-truth ../../videoPreprocessor/ground_truth.json \
        --fps 30 \
        --output match_analysis_final.json
"""

import json
import argparse
from pathlib import Path


# ═══ RALLY FUSION ═══

def fuse_rallies(rule_rallies: list, ai_rallies: list, fps: float,
                  iou_threshold: float = 0.3) -> list:
    """
    Fuse rule-based and AI rally detections.

    Matching: Two rallies match if their temporal IoU > iou_threshold.
    
    IoU = intersection_frames / union_frames
    
    For matched rallies, take the UNION of their boundaries (wider is safer).
    Confidence based on agreement.
    """
    # Match rule rallies to AI rallies by IoU
    matched_rule = set()
    matched_ai = set()
    fused = []

    for ri, rule in enumerate(rule_rallies):
        best_iou = 0
        best_ai = -1

        for ai_idx, ai in enumerate(ai_rallies):
            if ai_idx in matched_ai:
                continue

            # Compute temporal IoU
            inter_start = max(rule["start_frame"], ai["start_frame"])
            inter_end = min(rule["end_frame"], ai["end_frame"])
            intersection = max(0, inter_end - inter_start)

            union_start = min(rule["start_frame"], ai["start_frame"])
            union_end = max(rule["end_frame"], ai["end_frame"])
            union = union_end - union_start

            iou = intersection / max(union, 1)

            if iou > best_iou:
                best_iou = iou
                best_ai = ai_idx

        if best_iou >= iou_threshold and best_ai >= 0:
            # CONFIRMED: both agree
            matched_rule.add(ri)
            matched_ai.add(best_ai)
            ai = ai_rallies[best_ai]

            fused.append({
                "start_frame": min(rule["start_frame"], ai["start_frame"]),
                "end_frame": max(rule["end_frame"], ai["end_frame"]),
                "confidence": "confirmed",
                "iou": round(best_iou, 3),
                "sources": ["rule_based", "vjepa2"],
                "rule_range": [rule["start_frame"], rule["end_frame"]],
                "ai_range": [ai["start_frame"], ai["end_frame"]],
            })

    # Unmatched rule-only rallies
    for ri, rule in enumerate(rule_rallies):
        if ri not in matched_rule:
            fused.append({
                "start_frame": rule["start_frame"],
                "end_frame": rule["end_frame"],
                "confidence": "probable_rule",
                "iou": 0,
                "sources": ["rule_based"],
                "rule_range": [rule["start_frame"], rule["end_frame"]],
                "ai_range": None,
            })

    # Unmatched AI-only rallies
    for ai_idx, ai in enumerate(ai_rallies):
        if ai_idx not in matched_ai:
            fused.append({
                "start_frame": ai["start_frame"],
                "end_frame": ai["end_frame"],
                "confidence": "probable_ai",
                "iou": 0,
                "sources": ["vjepa2"],
                "rule_range": None,
                "ai_range": [ai["start_frame"], ai["end_frame"]],
            })

    # Sort by start frame and assign indices
    fused.sort(key=lambda x: x["start_frame"])
    for i, r in enumerate(fused):
        r["idx"] = i + 1
        r["start_sec"] = round(r["start_frame"] / fps, 2)
        r["end_sec"] = round(r["end_frame"] / fps, 2)
        r["duration_sec"] = round((r["end_frame"] - r["start_frame"]) / fps, 2)

    return fused


def single_source_rallies(rallies: list, source: str, fps: float) -> list:
    """Wrap single-source rallies into fused format."""
    fused = []
    for r in rallies:
        fused.append({
            "idx": r.get("idx", len(fused) + 1),
            "start_frame": r["start_frame"],
            "end_frame": r["end_frame"],
            "start_sec": round(r["start_frame"] / fps, 2),
            "end_sec": round(r["end_frame"] / fps, 2),
            "duration_sec": round((r["end_frame"] - r["start_frame"]) / fps, 2),
            "confidence": "single_source",
            "sources": [source],
        })
    return fused


def fuse_rallies_multi(source_list: list, fps: float, iou_threshold: float = 0.3) -> list:
    """
    Fuse N rally sources using IoU-based clustering.

    source_list: [(source_name, [rally_dicts]), ...]
    Each rally_dict must have start_frame and end_frame.

    Algorithm:
      1. Pool all rallies from all sources, tagged by source.
      2. Union-find: connect any two rallies from *different* sources
         whose temporal IoU >= iou_threshold.
      3. Each connected component → one fused rally (union of boundaries).
      4. Confidence based on how many distinct sources agreed:
           all_confirmed  — all 3 sources agree
           confirmed      — any 2 sources agree
           probable_{src} — only 1 source detected it
    """
    all_rallies = []
    for src_name, rallies in source_list:
        for r in rallies:
            all_rallies.append({
                "source":      src_name,
                "start_frame": r["start_frame"],
                "end_frame":   r["end_frame"],
            })

    n = len(all_rallies)
    if n == 0:
        return []

    # Union-Find
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    def iou(a, b):
        inter = max(0, min(a["end_frame"], b["end_frame"]) - max(a["start_frame"], b["start_frame"]))
        span  = max(a["end_frame"], b["end_frame"]) - min(a["start_frame"], b["start_frame"])
        return inter / max(span, 1)

    for i in range(n):
        for j in range(i + 1, n):
            if (all_rallies[i]["source"] != all_rallies[j]["source"] and
                    iou(all_rallies[i], all_rallies[j]) >= iou_threshold):
                union(i, j)

    # Group into clusters
    from collections import defaultdict
    clusters = defaultdict(list)
    for i, r in enumerate(all_rallies):
        clusters[find(i)].append(r)

    total_sources = len(source_list)
    fused = []
    for cluster in clusters.values():
        srcs_in_cluster = list({r["source"] for r in cluster})
        n_agree         = len(srcs_in_cluster)
        start           = min(r["start_frame"] for r in cluster)
        end             = max(r["end_frame"]   for r in cluster)

        if n_agree >= total_sources:
            confidence = "all_confirmed"
        elif n_agree >= 2:
            confidence = "confirmed"
        else:
            confidence = f"probable_{srcs_in_cluster[0]}"

        fused.append({
            "start_frame":    start,
            "end_frame":      end,
            "confidence":     confidence,
            "sources":        srcs_in_cluster,
            "n_sources_agree": n_agree,
        })

    fused.sort(key=lambda x: x["start_frame"])
    for i, r in enumerate(fused):
        r["idx"]          = i + 1
        r["start_sec"]    = round(r["start_frame"] / fps, 2)
        r["end_sec"]      = round(r["end_frame"]   / fps, 2)
        r["duration_sec"] = round((r["end_frame"] - r["start_frame"]) / fps, 2)

    return fused


# ═══ SHOT FUSION ═══

def fuse_shots(rule_shots: list, ai_shots: list, fps: float,
                tolerance_frames: int = 15) -> list:
    """
    Fuse rule-based and AI shot detections.

    Matching: Two shots match if contact frames are within tolerance_frames.
    
    Priority:
      1. CONFIRMED: both detect within tolerance → highest confidence
      2. RULE_ONLY: rule-based detected, AI missed → medium
      3. AI_ONLY: AI detected, rule missed → medium
    
    For confirmed shots:
      - Contact frame = average of both
      - Player = agree or prefer AI (better at player assignment)
    """
    matched_rule = set()
    matched_ai = set()
    fused = []

    # Match rule shots to AI shots
    for ri, rule_shot in enumerate(rule_shots):
        rule_frame = rule_shot.get("contact_frame",
                                    (rule_shot.get("clip_range", [0, 0])[0] +
                                     rule_shot.get("clip_range", [0, 0])[1]) // 2)
        best_dist = float("inf")
        best_ai = -1

        for ai_idx, ai_shot in enumerate(ai_shots):
            if ai_idx in matched_ai:
                continue
            ai_frame = ai_shot.get("contact_frame", 0)
            dist = abs(rule_frame - ai_frame)
            if dist < best_dist and dist <= tolerance_frames:
                best_dist = dist
                best_ai = ai_idx

        if best_ai >= 0:
            # CONFIRMED
            matched_rule.add(ri)
            matched_ai.add(best_ai)
            ai_shot = ai_shots[best_ai]
            ai_frame = ai_shot.get("contact_frame", 0)

            # Prefer AI player assignment (100% accuracy in our tests)
            player = ai_shot.get("player", rule_shot.get("player"))

            fused.append({
                "contact_frame": (rule_frame + ai_frame) // 2,
                "player": player,
                "confidence": "confirmed",
                "fusion_distance": int(best_dist),
                "sources": ["rule_based", "vjepa2"],
                "rule_contact": rule_frame,
                "ai_contact": ai_frame,
                "ai_confidence": ai_shot.get("confidence"),
                "rule_confidence": rule_shot.get("confidence"),
                # Carry lane1 MS-TCN S3 classification if present
                "shot_type":            rule_shot.get("shot_type"),
                "shot_type_confidence": rule_shot.get("shot_type_confidence"),
                "shot_type_source":     rule_shot.get("shot_type_source"),
                "is_serve": rule_shot.get("is_serve", ai_shot.get("is_serve", False)),
            })

    # Unmatched rule-only shots
    for ri, rule_shot in enumerate(rule_shots):
        if ri not in matched_rule:
            rule_frame = rule_shot.get("contact_frame",
                                        (rule_shot.get("clip_range", [0, 0])[0] +
                                         rule_shot.get("clip_range", [0, 0])[1]) // 2)
            fused.append({
                "contact_frame":    rule_frame,
                "player":           rule_shot.get("player"),
                "confidence":       "rule_only",
                "sources":          ["rule_based"],
                "rule_confidence":  rule_shot.get("confidence"),
                "is_serve":         rule_shot.get("is_serve", False),
                # Carry lane1 MS-TCN S3 classification if present
                "shot_type":            rule_shot.get("shot_type"),
                "shot_type_confidence": rule_shot.get("shot_type_confidence"),
                "shot_type_source":     rule_shot.get("shot_type_source"),
            })

    # Unmatched AI-only shots
    for ai_idx, ai_shot in enumerate(ai_shots):
        if ai_idx not in matched_ai:
            fused.append({
                "contact_frame": ai_shot.get("contact_frame", 0),
                "player": ai_shot.get("player"),
                "confidence": "ai_only",
                "sources": ["vjepa2"],
                "ai_confidence": ai_shot.get("confidence"),
                "is_serve": ai_shot.get("is_serve", False),
            })

    # Sort by contact frame
    fused.sort(key=lambda x: x["contact_frame"])

    # Assign indices and timestamps
    for i, s in enumerate(fused):
        s["global_idx"] = i + 1
        s["contact_sec"] = round(s["contact_frame"] / fps, 2)

    return fused


def single_source_shots(shots: list, source: str, fps: float) -> list:
    """Wrap single-source shots into fused format."""
    fused = []
    for s in shots:
        contact = s.get("contact_frame",
                        (s.get("clip_range", [0, 0])[0] + s.get("clip_range", [0, 0])[1]) // 2)
        fused.append({
            "global_idx": len(fused) + 1,
            "contact_frame": contact,
            "contact_sec": round(contact / fps, 2),
            "player": s.get("player"),
            "confidence": "single_source",
            "sources": [source],
            "is_serve": s.get("is_serve", False),
        })
    return fused


# ═══ ASSIGN SHOTS TO RALLIES + SCORING ═══

def assign_shots_to_rallies(fused_rallies: list, fused_shots: list, fps: float = 30) -> list:
    """
    Assign each shot to the rally it falls within, then compute:
      - Who served each rally (first shot's player)
      - Who won each rally (using serve-based logic)
      - Running score after each rally (BWF rally point scoring)

    SERVE-BASED WINNER LOGIC:
      In badminton, the winner of a rally serves in the NEXT rally.
      So: Rally N winner = Rally N+1 server.

      If near serves Rally 1 AND near serves Rally 2 → near won Rally 1
      If near serves Rally 1 BUT far serves Rally 2 → far won Rally 1
      Last rally winner = determined by context (last shot player as fallback)

      This is more reliable than guessing from "who hit the last shot"
      because the serve is a visible FACT in the video.
    """
    # Step 1: Assign shots to rallies
    for rally in fused_rallies:
        rally["shots"] = []

    for shot in fused_shots:
        frame = shot["contact_frame"]
        assigned = False
        for rally in fused_rallies:
            if rally["start_frame"] <= frame <= rally["end_frame"]:
                shot_idx = len(rally["shots"]) + 1
                shot["shot_idx"] = shot_idx
                shot["rally_idx"] = rally["idx"]
                if shot_idx == 1:
                    shot["is_serve"] = True
                rally["shots"].append(shot)
                assigned = True
                break

        if not assigned:
            shot["rally_idx"] = None
            shot["shot_idx"] = None

    # Step 2: Determine who served each rally (first shot's player)
    for rally in fused_rallies:
        rally["num_shots"] = len(rally["shots"])
        rally["sequence"] = [s["player"] for s in rally["shots"]]

        if rally["shots"]:
            first_shot = rally["shots"][0]
            rally["server"] = first_shot.get("player")
        else:
            rally["server"] = None

    # Step 3: Determine winners using serve-based logic
    #
    # RULES:
    #   Rally N winner = Rally N+1 server
    #   (whoever won the rally gets to serve next in BWF rally point scoring)
    #
    # EXCEPTIONS:
    #   Rally 1: First server is determined by coin toss, NOT by winning.
    #            Score starts at 0-0. Rally 1 winner is determined by
    #            who serves Rally 2 (serve-based), not by who served Rally 1.
    #
    #   Last rally: No next rally exists. Winner must be inferred from:
    #            - Shuttle landing (in/out/net) — NOT YET IMPLEMENTED
    #            - Player body language — NOT YET IMPLEMENTED
    #            - Fallback: last shot player (UNRELIABLE — could be an error)
    #            This is marked as "last_rally_unconfirmed" to flag uncertainty.
    #
    # KNOWN LIMITATION — SHUTTLE TOSS vs SERVE:
    #   After a rally ends, the losing player often scoops/flicks the shuttle
    #   back to the opponent. This is NOT a serve. A real serve requires:
    #     - Player standing in service box position
    #     - Upright ready stance (not bending to pick up)
    #     - Shuttle held before contact
    #     - Both players in ready position
    #   Currently we rely on Phase 4B/4C to distinguish serves from tosses.
    #   Future: add pose-based serve validation.

    for i in range(len(fused_rallies)):
        if i == 0:
            # FIRST RALLY: score starts 0-0
            # Winner determined by who serves Rally 2 (if Rally 2 exists)
            if len(fused_rallies) > 1:
                next_server = fused_rallies[1].get("server")
                if next_server:
                    fused_rallies[i]["winner"] = next_server
                    fused_rallies[i]["winner_source"] = "serve_logic"
                else:
                    fused_rallies[i]["winner"] = None
                    fused_rallies[i]["winner_source"] = "unknown"
            else:
                # Only 1 rally in the whole match
                fused_rallies[i]["winner"] = None
                fused_rallies[i]["winner_source"] = "last_rally_unconfirmed"

        elif i + 1 < len(fused_rallies):
            # MIDDLE RALLIES: standard serve-based logic
            next_server = fused_rallies[i + 1].get("server")
            if next_server:
                fused_rallies[i]["winner"] = next_server
                fused_rallies[i]["winner_source"] = "serve_logic"
            else:
                if fused_rallies[i]["shots"]:
                    fused_rallies[i]["winner"] = fused_rallies[i]["shots"][-1]["player"]
                    fused_rallies[i]["winner_source"] = "last_shot_fallback"
                else:
                    fused_rallies[i]["winner"] = None
                    fused_rallies[i]["winner_source"] = None

        else:
            # LAST RALLY: no next rally to check serve
            # TODO: Detect winner from:
            #   1. Shuttle landing position (in court = hitter wins, out/net = hitter loses)
            #   2. Player body language (celebration vs disappointment)
            # For now: mark as unconfirmed with last-shot fallback
            if fused_rallies[i]["shots"]:
                last_player = fused_rallies[i]["shots"][-1]["player"]
                fused_rallies[i]["winner"] = last_player
                fused_rallies[i]["winner_source"] = "last_rally_unconfirmed"
            else:
                fused_rallies[i]["winner"] = None
                fused_rallies[i]["winner_source"] = "last_rally_unconfirmed"

    # Step 4: Compute running score (BWF rally point scoring)
    # Score starts at 0-0 BEFORE Rally 1
    near_score = 0
    far_score = 0

    for rally in fused_rallies:
        # Score BEFORE this rally
        rally["score_before"] = {"near": near_score, "far": far_score}

        winner = rally.get("winner")
        if winner == "near":
            near_score += 1
        elif winner == "far":
            far_score += 1

        # Score AFTER this rally
        rally["score_after"] = {"near": near_score, "far": far_score}

        # Winning shot info
        if rally["shots"]:
            last_shot = rally["shots"][-1]
            cls = last_shot.get("classification", {})
            shot_type_info = cls.get("shot_type", {})
            if isinstance(shot_type_info, dict):
                rally["winning_shot"] = shot_type_info.get("prediction")
            else:
                rally["winning_shot"] = shot_type_info
        else:
            rally["winning_shot"] = None

    # Store final score
    final_score = {"near": near_score, "far": far_score}

    return fused_rallies, final_score


# ═══ ATTACH V-JEPA 2 CLASSIFICATION ═══

def attach_classification(fused_shots: list, vjepa_data: dict,
                           tolerance_frames: int = 20) -> list:
    """
    Attach Phase 4C shot classification predictions to fused shots.

    Matches by closest contact frame within tolerance.
    """
    vjepa_shots = vjepa_data.get("shots", [])

    for shot in fused_shots:
        frame = shot["contact_frame"]
        best_dist = float("inf")
        best_match = None

        for vs in vjepa_shots:
            # Try different frame fields
            vs_frame = vs.get("clip_start_frame", 0)
            if vs.get("clip_end_frame"):
                vs_frame = (vs_frame + vs["clip_end_frame"]) // 2
            dist = abs(frame - vs_frame)
            if dist < best_dist and dist <= tolerance_frames:
                best_dist = dist
                best_match = vs

        if best_match:
            preds = best_match.get("predictions", {})
            shot["classification"] = {
                head: {
                    "prediction": preds.get(head, {}).get("prediction"),
                    "confidence": preds.get(head, {}).get("confidence"),
                }
                for head in ["shot_type", "technique", "direction", "width", "court_side"]
            }
            shot["classification"]["source"] = "vjepa2_phase4c"
        else:
            shot["classification"] = {
                "shot_type": {"prediction": None, "confidence": None},
                "technique": {"prediction": None, "confidence": None},
                "direction": {"prediction": None, "confidence": None},
                "width": {"prediction": None, "confidence": None},
                "court_side": {"prediction": None, "confidence": None},
                "source": "unmatched",
            }

    return fused_shots


# ═══ GROUND TRUTH COMPARISON ═══

def compare_with_ground_truth(fused_rallies: list, fused_shots: list,
                               gt_path: str, fps: float) -> dict:
    """Compare fused results against ground truth."""
    with open(gt_path) as f:
        gt = json.load(f)

    total_frames = gt["metadata"]["total_frames"]

    # Rally comparison (frame-level)
    gt_rally_frames = set()
    for seg in gt["segments"]:
        if seg["type"] == "rally":
            for f in range(seg["start_frame"], seg["end_frame"]):
                gt_rally_frames.add(f)

    fused_rally_frames = set()
    for r in fused_rallies:
        for f in range(r["start_frame"], r["end_frame"]):
            fused_rally_frames.add(f)

    rally_tp = len(gt_rally_frames & fused_rally_frames)
    rally_fp = len(fused_rally_frames - gt_rally_frames)
    rally_fn = len(gt_rally_frames - fused_rally_frames)
    rally_precision = rally_tp / max(rally_tp + rally_fp, 1)
    rally_recall = rally_tp / max(rally_tp + rally_fn, 1)
    rally_f1 = 2 * rally_precision * rally_recall / max(rally_precision + rally_recall, 1e-8)

    # Shot comparison
    gt_shots = []
    for seg in gt["segments"]:
        if seg["type"] != "rally":
            continue
        for shot in seg.get("shots", []):
            contact = (shot["clip_start_frame"] + shot["clip_end_frame"]) // 2
            gt_shots.append({
                "contact_frame": contact,
                "player": shot["player"],
                "shot_type": shot.get("shot_type"),
            })

    # Match fused shots to GT
    tolerance = 15
    matched_gt = set()
    matched_fused = set()
    correct_player = 0

    for fi, fs in enumerate(fused_shots):
        best_dist = float("inf")
        best_gi = -1
        for gi, gs in enumerate(gt_shots):
            if gi in matched_gt:
                continue
            dist = abs(fs["contact_frame"] - gs["contact_frame"])
            if dist < best_dist and dist <= tolerance:
                best_dist = dist
                best_gi = gi
        if best_gi >= 0:
            matched_fused.add(fi)
            matched_gt.add(best_gi)
            if fs.get("player") == gt_shots[best_gi]["player"]:
                correct_player += 1

    shot_tp = len(matched_fused)
    shot_fp = len(fused_shots) - shot_tp
    shot_fn = len(gt_shots) - len(matched_gt)
    shot_precision = shot_tp / max(shot_tp + shot_fp, 1)
    shot_recall = shot_tp / max(shot_tp + shot_fn, 1)
    shot_f1 = 2 * shot_precision * shot_recall / max(shot_precision + shot_recall, 1e-8)

    # Confidence breakdown
    confirmed_shots = [s for s in fused_shots if s.get("confidence") == "confirmed"]
    rule_only = [s for s in fused_shots if s.get("confidence") == "rule_only"]
    ai_only = [s for s in fused_shots if s.get("confidence") == "ai_only"]

    return {
        "rally_detection": {
            "gt_rallies": len([s for s in gt["segments"] if s["type"] == "rally"]),
            "fused_rallies": len(fused_rallies),
            "confirmed": len([r for r in fused_rallies if r.get("confidence") == "confirmed"]),
            "frame_precision": round(rally_precision, 4),
            "frame_recall": round(rally_recall, 4),
            "frame_f1": round(rally_f1, 4),
        },
        "shot_detection": {
            "gt_shots": len(gt_shots),
            "fused_shots": len(fused_shots),
            "confirmed": len(confirmed_shots),
            "rule_only": len(rule_only),
            "ai_only": len(ai_only),
            "true_positives": shot_tp,
            "false_positives": shot_fp,
            "false_negatives": shot_fn,
            "precision": round(shot_precision, 4),
            "recall": round(shot_recall, 4),
            "f1": round(shot_f1, 4),
            "player_accuracy": round(correct_player / max(shot_tp, 1), 4),
        },
    }


# ═══ BUILD OUTPUT ═══

def build_output(fused_rallies, fused_shots, fps, total_frames, sources_used, final_score=None, gt_comparison=None):
    """Build the final match_analysis JSON."""

    # Derive breaks from gaps between rallies
    breaks = []
    all_boundaries = [(0, "start")]
    for r in fused_rallies:
        all_boundaries.append((r["start_frame"], "rally_start"))
        all_boundaries.append((r["end_frame"], "rally_end"))
    all_boundaries.append((total_frames, "end"))
    all_boundaries.sort()

    break_idx = 0
    for i in range(len(all_boundaries) - 1):
        f1, t1 = all_boundaries[i]
        f2, t2 = all_boundaries[i + 1]
        if t1 in ("start", "rally_end") and t2 in ("rally_start", "end"):
            if f2 - f1 > 5:  # min 5 frames
                break_idx += 1
                breaks.append({
                    "idx": break_idx,
                    "start_frame": f1,
                    "end_frame": f2,
                    "start_sec": round(f1 / fps, 2),
                    "end_sec": round(f2 / fps, 2),
                    "duration_sec": round((f2 - f1) / fps, 2),
                })

    # Summary stats
    by_type = {}
    by_technique = {}
    by_direction = {}
    by_player = {"near": 0, "far": 0}

    for shot in fused_shots:
        player = shot.get("player", "near")
        if player in by_player:
            by_player[player] += 1

        cls = shot.get("classification", {})
        st = cls.get("shot_type", {}).get("prediction")
        if st:
            by_type[st] = by_type.get(st, 0) + 1
        tech = cls.get("technique", {}).get("prediction")
        if tech:
            by_technique[tech] = by_technique.get(tech, 0) + 1
        dirn = cls.get("direction", {}).get("prediction")
        if dirn:
            by_direction[dirn] = by_direction.get(dirn, 0) + 1

    confidence_breakdown = {
        "confirmed": len([s for s in fused_shots if s.get("confidence") == "confirmed"]),
        "rule_only": len([s for s in fused_shots if s.get("confidence") == "rule_only"]),
        "ai_only": len([s for s in fused_shots if s.get("confidence") == "ai_only"]),
        "single_source": len([s for s in fused_shots if s.get("confidence") == "single_source"]),
    }

    output = {
        "metadata": {
            "fps": fps,
            "total_frames": total_frames,
            "duration_sec": round(total_frames / fps, 2),
            "sources": sources_used,
            "taxonomy_version": "v3_final",
            "pipeline": "ProLens Phase 5 Fusion",
            "scoring_method": "bwf_rally_point",
            "winner_detection": "serve_based (Rally N winner = Rally N+1 server)",
        },
        "final_score": final_score or {"near": 0, "far": 0},
        "rallies": fused_rallies,
        "breaks": breaks,
        "summary": {
            "total_rallies": len(fused_rallies),
            "total_breaks": len(breaks),
            "total_shots": len(fused_shots),
            "final_score": final_score or {"near": 0, "far": 0},
            "by_type": by_type,
            "by_technique": by_technique,
            "by_direction": by_direction,
            "by_player": by_player,
            "confidence_breakdown": confidence_breakdown,
            "rally_stats": {
                "avg_duration_sec": round(
                    sum(r["duration_sec"] for r in fused_rallies) / max(len(fused_rallies), 1), 2
                ),
                "avg_shots_per_rally": round(
                    sum(r["num_shots"] for r in fused_rallies) / max(len(fused_rallies), 1), 1
                ),
            },
        },
    }

    if gt_comparison:
        output["ground_truth_comparison"] = gt_comparison

    return output


# ═══ PRINT ═══

def print_summary(output, output_path):
    s = output["summary"]
    fs = output.get("final_score", {})
    print(f"\n{'='*60}")
    print(f"Phase 5 Fusion Complete")
    print(f"{'='*60}")
    print(f"\n  Output: {output_path}")
    print(f"  Sources: {output['metadata']['sources']}")

    print(f"\n  FINAL SCORE: Near {fs.get('near',0)} - Far {fs.get('far',0)}")

    print(f"\n  Rallies: {s['total_rallies']}")
    print(f"  Breaks: {s['total_breaks']}")
    print(f"  Shots: {s['total_shots']}")

    # Score progression
    print(f"\n  Score progression (0-0 start, BWF rally point):")
    for r in output.get("rallies", []):
        sb = r.get("score_before", {})
        sa = r.get("score_after", {})
        src = r.get("winner_source") or ""
        flag = " ⚠" if "unconfirmed" in src else ""
        server = r.get('server') or '?'
        winner = r.get('winner') or '?'
        print(f"    R{r['idx']}: {sb.get('near',0)}-{sb.get('far',0)} → "
              f"server={server:4s} winner={winner:4s} ({src}) → "
              f"{sa.get('near',0)}-{sa.get('far',0)}{flag}")

    cb = s["confidence_breakdown"]
    print(f"\n  Shot confidence breakdown:")
    print(f"    Confirmed (both agree): {cb['confirmed']}")
    print(f"    Rule-only:              {cb['rule_only']}")
    print(f"    AI-only:                {cb['ai_only']}")
    print(f"    Single source:          {cb['single_source']}")

    if s["by_type"]:
        print(f"\n  Shot types: {s['by_type']}")
    print(f"  Players: {s['by_player']}")
    print(f"  Rally stats: avg {s['rally_stats']['avg_duration_sec']}s, "
          f"avg {s['rally_stats']['avg_shots_per_rally']} shots/rally")

    gt = output.get("ground_truth_comparison")
    if gt:
        print(f"\n  vs Ground Truth:")
        rd = gt["rally_detection"]
        print(f"    Rallies: GT={rd['gt_rallies']} Fused={rd['fused_rallies']} "
              f"Confirmed={rd['confirmed']} F1={rd['frame_f1']:.2f}")
        sd = gt["shot_detection"]
        print(f"    Shots:   GT={sd['gt_shots']} Fused={sd['fused_shots']} "
              f"Confirmed={sd['confirmed']} Rule-only={sd['rule_only']} AI-only={sd['ai_only']}")
        print(f"    Shot P={sd['precision']:.1%} R={sd['recall']:.1%} F1={sd['f1']:.2f} "
              f"Player={sd['player_accuracy']:.1%}")


# ═══ MAIN ═══

def load_json(path):
    if path and Path(path).exists():
        with open(path) as f:
            return json.load(f)
    return None


def main():
    parser = argparse.ArgumentParser(description="Phase 5: Fuse rule-based + AI detections")
    parser.add_argument("--output", default="match_analysis_final.json")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--total-frames", type=int, default=0, help="Auto-detected if not set")

    # Rally sources
    parser.add_argument("--rule-rallies", help="Phase 2 rallies JSON")
    parser.add_argument("--ai-rallies", help="Phase 4A rallies JSON")

    # Shot sources
    parser.add_argument("--rule-shots",   help="Phase 3A rule-based shots JSON")
    parser.add_argument("--ai-shots",     help="Phase 4B V-JEPA 2 shots JSON")
    parser.add_argument("--mstcn-shots",  help="MS-TCN track shots JSON (exp007, mstcn_track/)")

    # Classification
    parser.add_argument("--vjepa-classification", help="Phase 4C classification JSON")

    # Ground truth
    parser.add_argument("--ground-truth", help="ground_truth.json for comparison")

    # Fusion parameters
    parser.add_argument("--rally-iou", type=float, default=0.3, help="Rally match IoU threshold")
    parser.add_argument("--shot-tolerance", type=int, default=15, help="Shot match frame tolerance")

    args = parser.parse_args()
    fps = args.fps

    print(f"[Phase 5: Fusion]")

    # Load available sources
    rule_rallies_data = load_json(args.rule_rallies)
    ai_rallies_data = load_json(args.ai_rallies)
    rule_shots_data   = load_json(args.rule_shots)
    ai_shots_data     = load_json(args.ai_shots)
    mstcn_shots_data  = load_json(args.mstcn_shots)
    vjepa_class_data  = load_json(args.vjepa_classification)
    gt_data = load_json(args.ground_truth)

    sources_used = []

    # ═══ RALLY FUSION (3 parallel tracks) ═══
    print(f"\n[Rally Fusion]")
    rule_rallies  = rule_rallies_data.get("rallies", [])  if rule_rallies_data  else []
    ai_rallies    = ai_rallies_data.get("rallies",   [])  if ai_rallies_data    else []
    mstcn_rallies = mstcn_shots_data.get("rallies",  [])  if mstcn_shots_data   else []

    # Build source list — only include sources that have data
    rally_sources = []
    if rule_rallies:
        rally_sources.append(("phase2_rule",    rule_rallies))
        sources_used.append("phase2_rule")
    if ai_rallies:
        rally_sources.append(("phase4a_vjepa2", ai_rallies))
        sources_used.append("phase4a_vjepa2")
    if mstcn_rallies:
        rally_sources.append(("mstcn_track",  mstcn_rallies))
        sources_used.append("mstcn_track")

    for src_name, src_rallies in rally_sources:
        print(f"  {src_name:<20s} {len(src_rallies)} rallies")

    if len(rally_sources) >= 2:
        fused_rallies = fuse_rallies_multi(rally_sources, fps, args.rally_iou)
    elif len(rally_sources) == 1:
        src_name, src_rallies = rally_sources[0]
        fused_rallies = single_source_rallies(src_rallies, src_name, fps)
    elif gt_data:
        print(f"  Using ground truth rally boundaries")
        gt_rallies = [s for s in gt_data["segments"] if s["type"] == "rally"]
        fused_rallies = single_source_rallies(gt_rallies, "ground_truth", fps)
        sources_used.append("ground_truth")
    else:
        print(f"  No rally data available!")
        fused_rallies = []

    all_conf   = len([r for r in fused_rallies if r.get("confidence") == "all_confirmed"])
    confirmed  = len([r for r in fused_rallies if r.get("confidence") == "confirmed"])
    print(f"  Fused: {len(fused_rallies)} rallies  "
          f"(all_confirmed={all_conf}  confirmed={confirmed})")

    # ═══ SHOT FUSION ═══
    print(f"\n[Shot Fusion]")
    rule_shots  = rule_shots_data.get("shots",  []) if rule_shots_data  else []
    ai_shots    = ai_shots_data.get("shots",    []) if ai_shots_data    else []
    mstcn_shots = mstcn_shots_data.get("shots", []) if mstcn_shots_data else []

    # MS-TCN track is the preferred AI second source for shot detection.
    # Fall back to V-JEPA Phase 4B shots if MS-TCN not available.
    ai_second = mstcn_shots or ai_shots
    ai_source = "mstcn_track" if mstcn_shots else "phase4b_vjepa2"

    if rule_shots and ai_second:
        print(f"  Rule-based (3A): {len(rule_shots)} shots")
        print(f"  AI second ({ai_source}): {len(ai_second)} shots")
        fused_shots = fuse_shots(rule_shots, ai_second, fps, args.shot_tolerance)
        sources_used.extend(["phase3a_rule", ai_source])
    elif rule_shots:
        print(f"  Rule-based only: {len(rule_shots)} shots")
        fused_shots = single_source_shots(rule_shots, "rule_based", fps)
        sources_used.append("phase3a_rule")
    elif ai_second:
        print(f"  AI only ({ai_source}): {len(ai_second)} shots")
        fused_shots = single_source_shots(ai_second, ai_source, fps)
        sources_used.append(ai_source)
    else:
        print(f"  No shot data available!")
        fused_shots = []

    confirmed = len([s for s in fused_shots if s.get("confidence") == "confirmed"])
    print(f"  Fused: {len(fused_shots)} shots ({confirmed} confirmed)")

    # ═══ ASSIGN SHOTS TO RALLIES + SCORING ═══
    print(f"\n[Assign shots to rallies + compute score]")
    fused_rallies, final_score = assign_shots_to_rallies(fused_rallies, fused_shots, fps)
    for r in fused_rallies:
        sc = r.get("score_after", {})
        src = r.get("winner_source", "")
        print(f"  Rally {r['idx']}: {r['num_shots']} shots | "
              f"server={r.get('server')} winner={r.get('winner')} ({src}) | "
              f"score: {sc.get('near',0)}-{sc.get('far',0)}")

    # ═══ ATTACH CLASSIFICATION ═══
    # Active classifier: Lane 3 (MS-TCN full cascade S1→S2→S3) only.
    # Lane 1 (MS-TCN --stage3-only) and Lane 2 (V-JEPA 4C) are available
    # but disabled until training data is sufficient. Enable them here.
    print(f"\n[Attach MS-TCN S3 shot_type (lane3 — full cascade S1→S2→S3)]")
    mstcn_by_frame = {s["contact_frame"]: s for s in mstcn_shots} if mstcn_shots else {}
    tol = args.shot_tolerance
    lane3_count = 0

    for shot in fused_shots:
        cf = shot.get("contact_frame", 0)
        lane3_match = next(
            (mstcn_by_frame[f] for f in range(cf - tol, cf + tol + 1)
             if f in mstcn_by_frame),
            None,
        )
        if lane3_match and lane3_match.get("shot_type"):
            shot["classification"] = {
                "shot_type":  {"prediction": lane3_match["shot_type"],
                               "confidence": lane3_match.get("confidence")},
                "technique":  {"prediction": None, "confidence": None},
                "direction":  {"prediction": None, "confidence": None},
                "width":      {"prediction": None, "confidence": None},
                "court_side": {"prediction": None, "confidence": None},
                "source":     "mstcn_s3_lane3",
            }
            lane3_count += 1
        else:
            # No lane3 match — leave classification empty for now
            shot.setdefault("classification", {
                "shot_type":  {"prediction": None, "confidence": None},
                "technique":  {"prediction": None, "confidence": None},
                "direction":  {"prediction": None, "confidence": None},
                "width":      {"prediction": None, "confidence": None},
                "court_side": {"prediction": None, "confidence": None},
                "source":     "unclassified",
            })

    unclassified = len(fused_shots) - lane3_count
    print(f"  lane3 MS-TCN S3 applied: {lane3_count}/{len(fused_shots)} shots")
    if unclassified:
        print(f"  Unclassified (no lane3 match): {unclassified} shots")

    # ═══ GROUND TRUTH COMPARISON ═══
    gt_comparison = None
    if gt_data:
        total_frames = gt_data["metadata"]["total_frames"]
        print(f"\n[Ground truth comparison]")
        gt_comparison = compare_with_ground_truth(fused_rallies, fused_shots, args.ground_truth, fps)
    else:
        total_frames = args.total_frames or max(
            (r["end_frame"] for r in fused_rallies), default=0
        )

    # ═══ BUILD & SAVE ═══
    output = build_output(fused_rallies, fused_shots, fps, total_frames,
                          list(set(sources_used)), final_score, gt_comparison)

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    print_summary(output, args.output)


if __name__ == "__main__":
    main()
