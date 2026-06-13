"""
eval_rule_based.py — Rule-based pipeline signal health evaluation.

Compares Phase 2 (rally segmentation) and Phase 3 (shot detection) outputs
against VideoAnnotator ground truth. Reports not just aggregate metrics but
per-signal health: which signals fire correctly vs incorrectly, which are
missing, and where the pipeline breaks down.

Usage:
    conda run -n vjepa2 python phase2/eval_rule_based.py --video IMG_3525
    conda run -n vjepa2 python phase2/eval_rule_based.py --video match2

Output:
    phase2/output/{video}_rule_eval.json
"""

import json
import argparse
import os
import sys
import numpy as np
from pathlib import Path
from collections import defaultdict

PROLENS = Path(__file__).parent.parent


# ─── Data loaders ─────────────────────────────────────────────────────────────

def load_ground_truth(video: str) -> dict:
    candidates = [
        PROLENS / "videoPreprocessor" / "ground_truth.json",          # IMG_3525 default
        PROLENS / "inputVideos" / video / "ground_truth.json",
        PROLENS / "videoPreprocessor" / "datasets" / video / "ground_truth.json",
    ]
    # For IMG_3525, ground_truth.json is directly in videoPreprocessor/
    if video == "IMG_3525":
        path = PROLENS / "videoPreprocessor" / "ground_truth.json"
    else:
        path = PROLENS / "inputVideos" / video / "ground_truth.json"
    if not path.exists():
        for c in candidates:
            if c.exists():
                path = c
                break
    with open(path) as f:
        return json.load(f)


def load_phase2_rallies(video: str) -> dict:
    path = PROLENS / "phase2" / "output" / f"{video}_rallies.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_phase3_shots(video: str) -> dict:
    path = PROLENS / "phase3" / "output" / f"{video}_shots.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_energy(video: str) -> dict:
    path = PROLENS / "phase2" / "output" / f"{video}_energy.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


# ─── Ground truth helpers ──────────────────────────────────────────────────────

def gt_frame_labels(segments: list, total_frames: int) -> np.ndarray:
    """Build per-frame binary array: 1=rally, 0=break."""
    labels = np.zeros(total_frames, dtype=int)
    for seg in segments:
        if seg["type"] == "rally":
            s = max(0, seg["start_frame"])
            e = min(total_frames, seg["end_frame"])
            labels[s:e] = 1
    return labels


def gt_shots_flat(segments: list) -> list:
    """Flatten all shots from all rally segments into a list."""
    shots = []
    for seg in segments:
        if seg["type"] == "rally":
            for sh in seg.get("shots", []):
                shots.append({
                    **sh,
                    "rally_start": seg["start_frame"],
                    "rally_end":   seg["end_frame"],
                    # midpoint of the contact zone as reference
                    "contact_center": (sh["clip_start_frame"] + sh["clip_end_frame"]) // 2,
                })
    return shots


# ─── Rally evaluation ─────────────────────────────────────────────────────────

def eval_rally_segmentation(gt_segments: list, pred_rallies: list,
                             total_frames: int, fps: float) -> dict:
    gt_labels   = gt_frame_labels(gt_segments, total_frames)
    pred_labels = np.zeros(total_frames, dtype=int)
    for r in pred_rallies:
        s = max(0, r["start_frame"])
        e = min(total_frames, r["end_frame"])
        pred_labels[s:e] = 1

    # Frame-level metrics
    tp = int(((pred_labels == 1) & (gt_labels == 1)).sum())
    fp = int(((pred_labels == 1) & (gt_labels == 0)).sum())
    fn = int(((pred_labels == 0) & (gt_labels == 1)).sum())
    tn = int(((pred_labels == 0) & (gt_labels == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-8)
    acc  = (tp + tn) / max(total_frames, 1)

    # GT rally list
    gt_rallies = [s for s in gt_segments if s["type"] == "rally"]

    # Per-rally IoU matching
    matched_pairs   = []   # (gt, pred, iou)
    unmatched_gt    = []
    false_positive_pred = list(range(len(pred_rallies)))

    for gi, gt_r in enumerate(gt_rallies):
        best_iou = 0.0
        best_pi  = -1
        for pi, pr in enumerate(pred_rallies):
            inter = max(0, min(gt_r["end_frame"], pr["end_frame"]) -
                           max(gt_r["start_frame"], pr["start_frame"]))
            union = (gt_r["end_frame"] - gt_r["start_frame"] +
                     pr["end_frame"] - pr["start_frame"] - inter)
            iou = inter / max(union, 1)
            if iou > best_iou:
                best_iou = iou
                best_pi  = pi
        if best_iou >= 0.3:
            matched_pairs.append((gt_r, pred_rallies[best_pi], round(best_iou, 3)))
            if best_pi in false_positive_pred:
                false_positive_pred.remove(best_pi)
        else:
            unmatched_gt.append(gt_r)

    iou_scores = [p[2] for p in matched_pairs]
    avg_iou    = round(float(np.mean(iou_scores)) if iou_scores else 0.0, 3)

    # Boundary errors for matched pairs
    start_errors = [abs(p[0]["start_frame"] - p[1]["start_frame"]) for p in matched_pairs]
    end_errors   = [abs(p[0]["end_frame"]   - p[1]["end_frame"])   for p in matched_pairs]
    avg_start_err_frames = round(float(np.mean(start_errors)) if start_errors else 0.0, 1)
    avg_end_err_frames   = round(float(np.mean(end_errors))   if end_errors   else 0.0, 1)
    avg_start_err_sec    = round(avg_start_err_frames / fps, 2)
    avg_end_err_sec      = round(avg_end_err_frames   / fps, 2)

    # Per-rally detail
    rally_detail = []
    for gt_r, pr_r, iou in matched_pairs:
        start_err = pr_r["start_frame"] - gt_r["start_frame"]  # + = predicted late
        end_err   = pr_r["end_frame"]   - gt_r["end_frame"]
        rally_detail.append({
            "gt_rally_idx":    gt_r["idx"],
            "gt_start":        gt_r["start_frame"],
            "gt_end":          gt_r["end_frame"],
            "pred_start":      pr_r["start_frame"],
            "pred_end":        pr_r["end_frame"],
            "iou":             iou,
            "start_err_frames": start_err,   # + = late, - = early
            "end_err_frames":   end_err,
            "start_err_sec":   round(start_err / fps, 2),
            "end_err_sec":     round(end_err   / fps, 2),
        })
    for gt_r in unmatched_gt:
        rally_detail.append({
            "gt_rally_idx": gt_r["idx"],
            "gt_start":     gt_r["start_frame"],
            "gt_end":       gt_r["end_frame"],
            "pred_start":   None,
            "pred_end":     None,
            "iou":          0.0,
            "status":       "MISSED",
        })
    for pi in false_positive_pred:
        pr_r = pred_rallies[pi]
        rally_detail.append({
            "pred_start":  pr_r["start_frame"],
            "pred_end":    pr_r["end_frame"],
            "status":      "FALSE_POSITIVE",
        })

    return {
        "frame_level": {
            "accuracy":   round(acc,  4),
            "precision":  round(prec, 4),
            "recall":     round(rec,  4),
            "f1":         round(f1,   4),
            "tp_frames":  tp,
            "fp_frames":  fp,
            "fn_frames":  fn,
            "tn_frames":  tn,
        },
        "segment_level": {
            "gt_rally_count":   len(gt_rallies),
            "pred_rally_count": len(pred_rallies),
            "matched":          len(matched_pairs),
            "missed_gt":        len(unmatched_gt),
            "false_positives":  len(false_positive_pred),
            "avg_iou":          avg_iou,
            "avg_start_err_frames": avg_start_err_frames,
            "avg_end_err_frames":   avg_end_err_frames,
            "avg_start_err_sec":    avg_start_err_sec,
            "avg_end_err_sec":      avg_end_err_sec,
        },
        "rally_detail": rally_detail,
    }


# ─── Shot evaluation ──────────────────────────────────────────────────────────

def eval_shot_detection(gt_segments: list, pred_shots: list,
                        total_frames: int, fps: float,
                        match_tolerance: int = 30) -> dict:
    gt_shots = gt_shots_flat(gt_segments)

    # Build GT frame labels for context (to classify FP shots as in-break)
    gt_labels = gt_frame_labels(gt_segments, total_frames)

    used_gt = set()
    tp_pairs = []    # (gt_shot, pred_shot)
    false_positives = []

    for ps in pred_shots:
        pf = ps["contact_frame"]
        best_dist = match_tolerance + 1
        best_gi   = -1
        for gi, gs in enumerate(gt_shots):
            if gi in used_gt:
                continue
            # Match if contact_frame falls within GT clip range ±tolerance
            dist = min(
                abs(pf - gs["contact_center"]),
                max(0, gs["clip_start_frame"] - pf),
                max(0, pf - gs["clip_end_frame"]),
            )
            if dist <= match_tolerance and dist < best_dist:
                best_dist = dist
                best_gi   = gi
        if best_gi >= 0:
            used_gt.add(best_gi)
            tp_pairs.append((gt_shots[best_gi], ps, best_dist))
        else:
            false_positives.append(ps)

    missed_gt = [gs for gi, gs in enumerate(gt_shots) if gi not in used_gt]

    n_gt   = len(gt_shots)
    n_pred = len(pred_shots)
    n_tp   = len(tp_pairs)
    n_fp   = len(false_positives)
    n_fn   = len(missed_gt)

    prec = n_tp / max(n_tp + n_fp, 1)
    rec  = n_tp / max(n_tp + n_fn, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-8)

    frame_offsets = [p[2] for p in tp_pairs]
    avg_frame_offset = round(float(np.mean(frame_offsets)) if frame_offsets else 0.0, 1)
    avg_sec_offset   = round(avg_frame_offset / fps, 3)

    # ── Signal analysis on TP shots ──
    sig_names = ["wrist_spike", "shuttle_reversal", "shuttle_proximity"]
    tp_signal_counts = defaultdict(int)
    for _, ps, _ in tp_pairs:
        sigs = ps.get("detection_signals", {})
        for s in sig_names:
            if sigs.get(s):
                tp_signal_counts[s] += 1

    # ── Signal analysis on FP shots ──
    fp_signal_counts = defaultdict(int)
    fp_in_break = 0
    for ps in false_positives:
        sigs = ps.get("detection_signals", {})
        for s in sig_names:
            if sigs.get(s):
                fp_signal_counts[s] += 1
        if ps["contact_frame"] < total_frames and gt_labels[ps["contact_frame"]] == 0:
            fp_in_break += 1

    # ── Signal analysis on missed GT shots ──
    missed_by_player = defaultdict(int)
    missed_by_shot_type = defaultdict(int)
    for gs in missed_gt:
        missed_by_player[gs["player"]] += 1
        missed_by_shot_type[gs["shot_type"]] += 1

    # ── Per-signal precision / recall ──
    # For each signal: how many TP shots had this signal? How many FP?
    signal_health = {}
    for s in sig_names:
        s_tp  = tp_signal_counts[s]
        s_fp  = fp_signal_counts[s]
        total_with_sig = s_tp + s_fp
        sig_prec = s_tp / max(total_with_sig, 1)
        sig_rec  = s_tp / max(n_tp, 1)   # fraction of TPs that used this signal
        signal_health[s] = {
            "fires_in_tp":  s_tp,
            "fires_in_fp":  s_fp,
            "tp_coverage":  round(s_tp / max(n_tp, 1), 3),   # how often this signal helps catch a real shot
            "fp_rate":      round(s_fp / max(n_fp, 1) if n_fp else 0.0, 3),  # how often this signal is a false alarm
            "signal_prec":  round(sig_prec, 3),
            "signal_rec":   round(sig_rec, 3),
        }

    # ── TP detail ──
    tp_detail = []
    for gs, ps, dist in tp_pairs:
        tp_detail.append({
            "gt_shot_type":    gs["shot_type"],
            "gt_player":       gs["player"],
            "gt_contact_zone": [gs["clip_start_frame"], gs["clip_end_frame"]],
            "pred_frame":      ps["contact_frame"],
            "frame_offset":    dist,
            "confidence":      ps["confidence"],
            "signals":         ps.get("detection_signals", {}),
        })

    # ── FP detail ──
    fp_detail = []
    for ps in false_positives:
        in_break = (ps["contact_frame"] < total_frames and
                    gt_labels[ps["contact_frame"]] == 0)
        fp_detail.append({
            "pred_frame":  ps["contact_frame"],
            "pred_sec":    round(ps["contact_frame"] / fps, 2),
            "confidence":  ps["confidence"],
            "in_break":    in_break,
            "signals":     ps.get("detection_signals", {}),
            "context":     {k: ps["context"].get(k) for k in
                            ["arm_height", "body_angle", "leg_stretch", "trunk_flexion"]
                            if k in ps.get("context", {})},
        })

    # ── Missed shot detail ──
    missed_detail = []
    for gs in missed_gt:
        missed_detail.append({
            "gt_shot_type":    gs["shot_type"],
            "gt_player":       gs["player"],
            "gt_contact_zone": [gs["clip_start_frame"], gs["clip_end_frame"]],
        })

    return {
        "counts": {
            "gt_shots":    n_gt,
            "pred_shots":  n_pred,
            "tp":          n_tp,
            "fp":          n_fp,
            "fn":          n_fn,
        },
        "metrics": {
            "precision":         round(prec, 4),
            "recall":            round(rec,  4),
            "f1":                round(f1,   4),
            "avg_frame_offset":  avg_frame_offset,
            "avg_sec_offset":    avg_sec_offset,
        },
        "signal_health":    signal_health,
        "fp_in_break_zone": fp_in_break,
        "fp_in_break_pct":  round(fp_in_break / max(n_fp, 1), 3),
        "missed_by_player":    dict(missed_by_player),
        "missed_by_shot_type": dict(missed_by_shot_type),
        "tp_detail":      tp_detail,
        "fp_detail":      fp_detail,
        "missed_detail":  missed_detail,
    }


# ─── Rally signal health (from energy.json) ───────────────────────────────────

def eval_rally_signals(gt_segments: list, energy_data: dict) -> dict:
    """
    For each per-frame signal in energy.json, compute how well it
    discriminates rally vs break frames. Signals that fire consistently
    during rallies and not during breaks are healthy. Signals with high
    false-alarm rates in breaks are noisy.
    """
    frames = energy_data["frames"]
    total  = len(frames)

    gt_labels = gt_frame_labels(gt_segments, total)

    # Continuous signals (floats) — threshold at > 0.5 or use raw value
    cont_signals = ["break_score", "rally_energy", "state_score",
                    "rally_conf", "break_conf", "inter_dist", "frame_diff"]

    # Boolean signals
    bool_signals = ["both_at_base", "one_still_one_moving",
                    "low_angular_vel", "both_upright", "either_explosive"]

    # Collect per-frame values
    signal_values = defaultdict(list)
    for f in frames:
        for s in cont_signals + bool_signals:
            if s in f:
                signal_values[s].append(f[s])

    rally_frames_idx  = np.where(gt_labels == 1)[0]
    break_frames_idx  = np.where(gt_labels == 0)[0]

    result = {}

    # Boolean signal health
    for s in bool_signals:
        vals = np.array(signal_values[s], dtype=float)
        if len(vals) != total:
            continue
        rally_fire = float(vals[rally_frames_idx].mean()) if len(rally_frames_idx) else 0.0
        break_fire = float(vals[break_frames_idx].mean()) if len(break_frames_idx) else 0.0
        # Good break signal: fires in break (break_fire high), quiet in rally (rally_fire low)
        # Good rally signal: fires in rally (rally_fire high), quiet in break (break_fire low)
        discrimination = abs(rally_fire - break_fire)
        result[s] = {
            "type":          "boolean",
            "fire_in_rally": round(rally_fire, 3),
            "fire_in_break": round(break_fire, 3),
            "discrimination": round(discrimination, 3),
            "role":          _infer_signal_role(s),
            "health":        _health_grade(discrimination, s),
        }

    # Continuous signal stats
    for s in cont_signals:
        vals = np.array(signal_values[s])
        if len(vals) != total:
            continue
        r_vals = vals[rally_frames_idx]
        b_vals = vals[break_frames_idx]
        result[s] = {
            "type":           "continuous",
            "rally_mean":     round(float(r_vals.mean()), 3) if len(r_vals) else None,
            "rally_std":      round(float(r_vals.std()),  3) if len(r_vals) else None,
            "break_mean":     round(float(b_vals.mean()), 3) if len(b_vals) else None,
            "break_std":      round(float(b_vals.std()),  3) if len(b_vals) else None,
            "separation":     round(abs(float(r_vals.mean()) - float(b_vals.mean())), 3)
                              if len(r_vals) and len(b_vals) else None,
            "role":           _infer_signal_role(s),
        }

    # Transition analysis: how fast does state_score respond to GT boundaries?
    transition_lag = []
    gt_rallies = [seg for seg in gt_segments if seg["type"] == "rally"]
    state_scores = np.array([f.get("state_score", 0) for f in frames])

    for r in gt_rallies:
        start = r["start_frame"]
        # Find first frame AFTER start where state_score > 0.1 (rally)
        window = state_scores[start:min(start+90, total)]
        crosses = np.where(window > 0.1)[0]
        if len(crosses) > 0:
            transition_lag.append(int(crosses[0]))
        end = r["end_frame"]
        # Find first frame AFTER end where state_score < -0.1 (break)
        window2 = state_scores[end:min(end+90, total)]
        crosses2 = np.where(window2 < -0.1)[0]
        if len(crosses2) > 0:
            transition_lag.append(int(crosses2[0]))

    result["_transition_analysis"] = {
        "avg_state_score_lag_frames": round(float(np.mean(transition_lag)), 1) if transition_lag else None,
        "note": "Frames after GT boundary until state_score crosses ±0.1 threshold",
    }

    return result


def _infer_signal_role(name: str) -> str:
    break_signals = {"both_at_base", "low_angular_vel", "both_upright",
                     "break_score", "break_conf"}
    rally_signals = {"either_explosive", "one_still_one_moving",
                     "rally_energy", "rally_conf", "state_score"}
    if name in break_signals: return "break_indicator"
    if name in rally_signals: return "rally_indicator"
    return "shared"


def _health_grade(discrimination: float, name: str) -> str:
    if discrimination >= 0.50: return "STRONG"
    if discrimination >= 0.25: return "MODERATE"
    if discrimination >= 0.10: return "WEAK"
    return "NOISE"


# ─── Print summary ─────────────────────────────────────────────────────────────

def print_summary(video: str, rally_eval: dict, shot_eval: dict,
                  signal_eval: dict, fps: float):
    W = 60
    print("\n" + "═" * W)
    print(f"  RULE-BASED EVALUATION — {video}")
    print("═" * W)

    # ── Rally segmentation ──
    fl = rally_eval["frame_level"]
    sl = rally_eval["segment_level"]
    print("\n── RALLY SEGMENTATION (Phase 2) ─────────────────────────")
    print(f"  GT rallies:          {sl['gt_rally_count']}")
    print(f"  Predicted rallies:   {sl['pred_rally_count']}")
    print(f"  Matched (IoU≥0.3):   {sl['matched']}")
    print(f"  Missed GT rallies:   {sl['missed_gt']}")
    print(f"  False positives:     {sl['false_positives']}")
    print(f"  Avg IoU:             {sl['avg_iou']:.3f}")
    print(f"  Frame Precision:     {fl['precision']:.3f}")
    print(f"  Frame Recall:        {fl['recall']:.3f}")
    print(f"  Frame F1:            {fl['f1']:.3f}")
    print(f"  Frame Accuracy:      {fl['accuracy']:.3f}")
    print(f"  Avg start boundary error: {sl['avg_start_err_frames']} frames ({sl['avg_start_err_sec']}s)")
    print(f"  Avg end boundary error:   {sl['avg_end_err_frames']} frames ({sl['avg_end_err_sec']}s)")

    print("\n  Per-rally IoU:")
    for d in rally_eval["rally_detail"]:
        status = d.get("status", "MATCHED")
        if status == "MATCHED":
            start_tag = f"{'LATE' if d['start_err_frames']>0 else 'EARLY'} {abs(d['start_err_frames'])}f"
            end_tag   = f"{'LATE' if d['end_err_frames']>0 else 'EARLY'} {abs(d['end_err_frames'])}f"
            print(f"    GT Rally {d['gt_rally_idx']}: IoU={d['iou']:.2f}  "
                  f"start={start_tag}  end={end_tag}")
        elif status == "MISSED":
            print(f"    GT Rally {d['gt_rally_idx']}: *** MISSED *** "
                  f"(GT frames {d['gt_start']}-{d['gt_end']})")
        else:
            print(f"    False-positive rally at frames {d['pred_start']}-{d['pred_end']}")

    # ── Shot detection ──
    if shot_eval:
        sc = shot_eval["counts"]
        sm = shot_eval["metrics"]
        print("\n── SHOT DETECTION (Phase 3) ──────────────────────────────")
        print(f"  GT shots:            {sc['gt_shots']}")
        print(f"  Predicted shots:     {sc['pred_shots']}")
        print(f"  True positives:      {sc['tp']}")
        print(f"  False positives:     {sc['fp']}  ({shot_eval['fp_in_break_pct']:.0%} in break zones)")
        print(f"  Missed (FN):         {sc['fn']}")
        print(f"  Precision:           {sm['precision']:.3f}")
        print(f"  Recall:              {sm['recall']:.3f}")
        print(f"  F1:                  {sm['f1']:.3f}")
        print(f"  Avg frame offset:    {sm['avg_frame_offset']} frames ({sm['avg_sec_offset']}s)")

        print("\n  Signal health (shot detection):")
        print(f"  {'Signal':<22} {'TP cov':>7} {'FP rate':>8} {'Sig Prec':>9} {'Fires in TP':>12} {'Fires in FP':>12}")
        print(f"  {'-'*22} {'-'*7} {'-'*8} {'-'*9} {'-'*12} {'-'*12}")
        for sig, sh in shot_eval["signal_health"].items():
            print(f"  {sig:<22} {sh['tp_coverage']:>7.1%} {sh['fp_rate']:>8.1%} "
                  f"{sh['signal_prec']:>9.1%} {sh['fires_in_tp']:>12} {sh['fires_in_fp']:>12}")

        if shot_eval["missed_by_shot_type"]:
            print("\n  Missed shots by type:")
            for t, n in sorted(shot_eval["missed_by_shot_type"].items(), key=lambda x: -x[1]):
                print(f"    {t:<20} {n} missed")

        if shot_eval["fp_detail"]:
            print("\n  False positive details:")
            for fp in shot_eval["fp_detail"][:8]:  # show first 8
                zone = "BREAK" if fp["in_break"] else "rally"
                sigs = [k for k, v in fp["signals"].items() if v]
                print(f"    frame {fp['pred_frame']:5d} ({fp['pred_sec']:5.1f}s)  "
                      f"conf={fp['confidence']:.2f}  zone={zone}  "
                      f"arm={fp['context'].get('arm_height','?')}  "
                      f"sigs={'+'.join(sigs)}")

    # ── Rally signal health ──
    if signal_eval:
        print("\n── RALLY SIGNAL HEALTH (Phase 2 energy signals) ─────────")
        print(f"  {'Signal':<28} {'Role':<18} {'Rally%':>7} {'Break%':>7} {'Discrim':>8} {'Grade':>8}")
        print(f"  {'-'*28} {'-'*18} {'-'*7} {'-'*7} {'-'*8} {'-'*8}")
        for name, info in signal_eval.items():
            if name.startswith("_"):
                continue
            if info["type"] == "boolean":
                print(f"  {name:<28} {info['role']:<18} "
                      f"{info['fire_in_rally']:>7.1%} {info['fire_in_break']:>7.1%} "
                      f"{info['discrimination']:>8.3f} {info['health']:>8}")
        print("\n  Continuous signal separation (rally_mean - break_mean):")
        for name, info in signal_eval.items():
            if name.startswith("_") or info["type"] != "continuous":
                continue
            if info["separation"] is not None:
                print(f"    {name:<20} rally={info['rally_mean']:+.3f}±{info['rally_std']:.3f}  "
                      f"break={info['break_mean']:+.3f}±{info['break_std']:.3f}  "
                      f"sep={info['separation']:.3f}")
        ta = signal_eval.get("_transition_analysis", {})
        if ta.get("avg_state_score_lag_frames") is not None:
            print(f"\n  State score transition lag: {ta['avg_state_score_lag_frames']} frames avg "
                  f"after GT boundary")

    print("\n" + "═" * W)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="IMG_3525",
                        help="Video stem name (e.g. IMG_3525 or match2)")
    parser.add_argument("--tolerance", type=int, default=30,
                        help="Shot match tolerance in frames (default 30)")
    args = parser.parse_args()

    video = args.video

    print(f"\nLoading data for {video}...")

    gt       = load_ground_truth(video)
    phase2   = load_phase2_rallies(video)
    phase3   = load_phase3_shots(video)
    energy   = load_energy(video)

    segments = gt["segments"]
    fps      = gt.get("metadata", {}).get("fps") or \
               (phase2["metadata"]["fps"] if phase2 else 29)
    total_frames = gt.get("metadata", {}).get("total_frames") or \
                   (phase2["metadata"]["total_frames"] if phase2 else
                    max(s["end_frame"] for s in segments) + 1)

    print(f"  GT segments: {len(segments)}, fps={fps}, total_frames={total_frames}")

    # ── Rally eval ──
    rally_eval = None
    if phase2:
        print(f"  Phase 2 rallies: {len(phase2['rallies'])}")
        rally_eval = eval_rally_segmentation(
            segments, phase2["rallies"], total_frames, fps)
    else:
        print(f"  Phase 2 output not found — skipping rally eval")

    # ── Shot eval ──
    shot_eval = None
    if phase3:
        print(f"  Phase 3 shots: {len(phase3['shots'])}")
        shot_eval = eval_shot_detection(
            segments, phase3["shots"], total_frames, fps, args.tolerance)
    else:
        print(f"  Phase 3 output not found — skipping shot eval")

    # ── Signal eval ──
    signal_eval = None
    if energy:
        print(f"  Energy frames: {len(energy['frames'])}")
        signal_eval = eval_rally_signals(segments, energy)
    else:
        print(f"  Energy data not found — skipping signal health eval")

    # ── Print ──
    print_summary(video, rally_eval or {}, shot_eval, signal_eval, fps)

    # ── Save JSON ──
    out = {
        "video":     video,
        "fps":       fps,
        "rally_segmentation": rally_eval,
        "shot_detection":     shot_eval,
        "rally_signal_health": signal_eval,
    }
    out_path = PROLENS / "phase2" / "output" / f"{video}_rule_eval.json"
    with open(out_path, "w") as f:
        # signal_eval contains numpy types — convert
        json.dump(out, f, indent=2, default=lambda x: float(x) if hasattr(x, "item") else str(x))
    print(f"\nSaved: {out_path}\n")


if __name__ == "__main__":
    main()
