"""
run_shot_classification.py — Phase 3 main pipeline.

Steps:
  1. Detect shots within rallies (shot_detector.py)
  2. Extract 32-frame clips per shot (clip_extractor.py)
  3. Classify shots:
     a. V-JEPA 2 + probe (if model exists) — PRIMARY
     b. Rule-based heuristics — FALLBACK
  4. Output match_analysis.json

Usage:
    # Rule-based only (no trained model yet)
    python run_shot_classification.py \
        --video ../IMG_3525.mp4 \
        --rallies ../phase2/output/IMG_3525_rallies.json \
        --tracks ../phase1/output/IMG_3525_tracks_players.json \
        --shuttle ../phase2/output/IMG_3525_shuttle_filtered.csv \
        --court ../phase0/court_config.json

    # With V-JEPA 2 model
    python run_shot_classification.py \
        --video ../IMG_3525.mp4 \
        --rallies ../phase2/output/IMG_3525_rallies.json \
        --tracks ../phase1/output/IMG_3525_tracks_players.json \
        --shuttle ../phase2/output/IMG_3525_shuttle_filtered.csv \
        --court ../phase0/court_config.json \
        --model output/shot_model.pt
"""

import json
import argparse
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 3: Shot Detection & Classification"
    )
    parser.add_argument("--video", required=True, help="Original match video")
    parser.add_argument("--rallies", required=True, help="rallies.json from Phase 2")
    parser.add_argument("--tracks", required=True, help="*_tracks_players.json from Phase 1")
    parser.add_argument("--shuttle", required=False, default=None,
                        help="*_shuttle_filtered.csv from Phase 2 (optional — skipped if missing)")
    parser.add_argument("--court", required=True, help="court_config.json from Phase 0")
    parser.add_argument("--model", default=None,
                        help="V-JEPA 2 probe model (optional, uses rule-based if missing)")
    parser.add_argument("--output-dir", default="output/", help="Output directory")
    parser.add_argument("--skip-clips", action="store_true",
                        help="Skip clip extraction (use existing clips)")
    parser.add_argument("--clip-half-width", type=int, default=16,
                        help="Frames before/after contact for clips")
    return parser.parse_args()


def run_pipeline(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem

    print("=" * 60)
    print("Phase 3: Shot Detection & Classification")
    print("=" * 60)
    print(f"\n[Input]")
    print(f"  Video:   {args.video}")
    print(f"  Rallies: {args.rallies}")
    print(f"  Tracks:  {args.tracks}")
    print(f"  Shuttle: {args.shuttle}")
    print(f"  Court:   {args.court}")
    print(f"  Model:   {args.model or '(none — rule-based only)'}")

    t_start = time.time()

    # ═══ Step 1: Shot Detection ═══
    print(f"\n{'─'*60}")
    print(f"Step 1: Shot Detection")
    print(f"{'─'*60}")

    from shot_detector import ShotDetector

    detector = ShotDetector(
        rallies_path=args.rallies,
        tracks_path=args.tracks,
        shuttle_csv_path=args.shuttle,
        court_config_path=args.court,
    )

    shots = detector.detect_shots()
    shots_json = detector.to_json(shots)

    shots_path = output_dir / f"{stem}_shots.json"
    with open(shots_path, "w") as f:
        json.dump(shots_json, f, indent=2)
    print(f"[Output] {shots_path} ({len(shots)} shots)")

    # ═══ Step 2: Clip Extraction ═══
    clips_dir = output_dir / "clips"

    if args.skip_clips and clips_dir.exists():
        print(f"\n{'─'*60}")
        print(f"Step 2: Clip Extraction (SKIPPED — using existing clips)")
        print(f"{'─'*60}")
    else:
        print(f"\n{'─'*60}")
        print(f"Step 2: Clip Extraction")
        print(f"{'─'*60}")

        from clip_extractor import extract_clips

        extract_clips(
            video_path=args.video,
            shots_path=str(shots_path),
            tracks_path=args.tracks,
            output_dir=str(clips_dir),
            clip_half_width=args.clip_half_width,
        )

    # ═══ Step 3: Classification ═══
    print(f"\n{'─'*60}")
    print(f"Step 3: Shot Classification")
    print(f"{'─'*60}")

    has_vjepa_model = args.model and Path(args.model).exists()

    # 3a: Rule-based (always runs)
    print(f"\n  [Rule-based classifier]")
    from rule_classifier import RuleClassifier

    rule_clf = RuleClassifier(
        court_config_path=args.court,
        shuttle_csv_path=args.shuttle,
    )

    rule_results = rule_clf.classify_all(
        str(shots_path),
        str(output_dir / f"{stem}_shots_rule.json"),
    )

    # 3b: V-JEPA 2 (if model exists)
    vjepa_results = None
    if has_vjepa_model:
        print(f"\n  [V-JEPA 2 classifier]")
        print(f"  Model: {args.model}")
        # TODO: Import and run V-JEPA 2 inference
        # from inference import VJEPAInference
        # vjepa_clf = VJEPAInference(model_path=args.model, ...)
        # vjepa_results = vjepa_clf.classify_all(clips_dir, shots_path)
        print(f"  (V-JEPA 2 inference — not yet implemented)")
    else:
        print(f"\n  [V-JEPA 2 classifier] No model found — using rule-based only")
        print(f"  To train: label clips with ShotLabeler → run train_shot_probe.py")

    # ═══ Step 4: Merge & Output ═══
    print(f"\n{'─'*60}")
    print(f"Step 4: Match Analysis Output")
    print(f"{'─'*60}")

    match_analysis = _build_match_analysis(
        shots_json, rule_results, vjepa_results, args, stem
    )

    analysis_path = output_dir / f"{stem}_match_analysis.json"
    with open(analysis_path, "w") as f:
        json.dump(match_analysis, f, indent=2)

    elapsed = time.time() - t_start

    # ═══ Summary ═══
    print(f"\n{'='*60}")
    print(f"Phase 3 Complete ({elapsed:.1f}s)")
    print(f"{'='*60}")

    summary = match_analysis["summary"]
    print(f"\n  Total shots: {summary['total_shots']}")
    print(f"  Classifier: {match_analysis['metadata']['classifier']}")
    print(f"\n  Shot distribution:")
    for player in ["near", "far"]:
        player_shots = summary["by_player"].get(player, {})
        total = player_shots.get("total", 0)
        print(f"    {player.upper()} ({total} shots):")
        for shot_type, count in sorted(
            ((k, v) for k, v in player_shots.items() if k != "total"),
            key=lambda x: -x[1],
        ):
            print(f"      {shot_type:20s}: {count}")

    print(f"\n  Rally breakdown:")
    for rally in summary.get("by_rally", []):
        seq = " → ".join(rally.get("sequence", []))
        print(f"    Rally {rally['rally_idx']}: {rally['shots']} shots")
        if seq:
            print(f"      {seq}")

    print(f"\n[Output Files]")
    print(f"  {shots_path}")
    print(f"  {output_dir / f'{stem}_shots_rule.json'}")
    print(f"  {analysis_path}")
    print(f"  {clips_dir}/ ({len(shots)} clips)")


def _build_match_analysis(
    shots_json: dict,
    rule_results: list,
    vjepa_results: list = None,
    args=None,
    stem: str = "",
) -> dict:
    """Build the final match_analysis.json combining all classifiers."""

    classified_shots = []
    for i, rule_r in enumerate(rule_results):
        rule_pred = rule_r["rule_classification"]

        # If V-JEPA 2 results exist, merge
        vjepa_pred = None
        if vjepa_results and i < len(vjepa_results):
            vjepa_pred = vjepa_results[i].get("vjepa_classification")

        # Final prediction: V-JEPA 2 if confident, else rule-based
        if vjepa_pred and vjepa_pred.get("confidence", 0) > 0.5:
            final_pred = vjepa_pred["prediction"]
            final_conf = vjepa_pred["confidence"]
            classifier_used = "vjepa2"
        else:
            final_pred = rule_pred["prediction"]
            final_conf = rule_pred["confidence"]
            classifier_used = "rule_based"

        shot = {
            "shot_idx": rule_r["shot_idx"],
            "rally_idx": rule_r["rally_idx"],
            "contact_frame": rule_r["contact_frame"],
            "contact_time_sec": rule_r["contact_time_sec"],
            "player": rule_r["player"],
            "is_serve": rule_r["is_serve"],
            "classification": {
                "final_prediction": final_pred,
                "final_confidence": round(final_conf, 2),
                "classifier_used": classifier_used,
                "rule_prediction": rule_pred["prediction"],
                "rule_confidence": round(rule_pred["confidence"], 2),
                "rule_reasoning": rule_pred["reasoning"],
            },
            "context": rule_r.get("context", {}),
        }

        if vjepa_pred:
            shot["classification"]["vjepa2_prediction"] = vjepa_pred["prediction"]
            shot["classification"]["vjepa2_confidence"] = round(vjepa_pred["confidence"], 2)
            shot["classification"]["agreement"] = (
                vjepa_pred["prediction"] == rule_pred["prediction"]
            )

        classified_shots.append(shot)

    # Build summary
    by_player = {"near": {}, "far": {}}
    for s in classified_shots:
        p = s["player"]
        t = s["classification"]["final_prediction"]
        by_player[p]["total"] = by_player[p].get("total", 0) + 1
        by_player[p][t] = by_player[p].get(t, 0) + 1

    # Rally breakdown
    rally_map = {}
    for s in classified_shots:
        ri = s["rally_idx"]
        if ri not in rally_map:
            rally_map[ri] = []
        rally_map[ri].append(s)

    by_rally = []
    for ri in sorted(rally_map.keys()):
        rally_shots = rally_map[ri]
        sequence = [s["classification"]["final_prediction"] for s in rally_shots]
        by_rally.append({
            "rally_idx": ri,
            "shots": len(rally_shots),
            "sequence": sequence,
        })

    return {
        "metadata": {
            "video": stem,
            "classifier": "vjepa2+rule" if vjepa_results else "rule_based",
            "model_path": args.model if args else None,
            "total_rallies": shots_json["metadata"]["total_rallies"],
        },
        "shots": classified_shots,
        "summary": {
            "total_shots": len(classified_shots),
            "by_player": by_player,
            "by_rally": by_rally,
        },
    }


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
