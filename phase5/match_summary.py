"""
match_summary.py — Generate coaching analytics from match_analysis_final.json.

Produces human-readable insights: player profiles, rally patterns, tendencies,
strengths/weaknesses, and actionable coaching recommendations.

Usage:
    python match_summary.py --input match_analysis_final.json
    python match_summary.py --input match_analysis_final.json --json summary.json
"""

import json
import argparse
from collections import Counter


def load_analysis(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def extract_shots(data: dict) -> list:
    """Extract flat list of classified shots."""
    shots = []
    for rally in data.get("rallies", []):
        for shot in rally.get("shots", []):
            cls = shot.get("classification", {})
            shots.append({
                "rally_idx": rally["idx"],
                "shot_idx": shot.get("shot_idx"),
                "player": shot.get("player"),
                "is_serve": shot.get("is_serve"),
                "confidence": shot.get("confidence"),
                "shot_type": cls.get("shot_type", {}).get("prediction") if isinstance(cls.get("shot_type"), dict) else cls.get("shot_type"),
                "technique": cls.get("technique", {}).get("prediction") if isinstance(cls.get("technique"), dict) else cls.get("technique"),
                "direction": cls.get("direction", {}).get("prediction") if isinstance(cls.get("direction"), dict) else cls.get("direction"),
                "width": cls.get("width", {}).get("prediction") if isinstance(cls.get("width"), dict) else cls.get("width"),
                "court_side": cls.get("court_side", {}).get("prediction") if isinstance(cls.get("court_side"), dict) else cls.get("court_side"),
            })
    return shots


def player_profile(shots: list, player: str) -> dict:
    """Build a player profile from their shots."""
    player_shots = [s for s in shots if s["player"] == player]
    if not player_shots:
        return {"total": 0}

    types = Counter(s["shot_type"] for s in player_shots if s["shot_type"])
    techniques = Counter(s["technique"] for s in player_shots if s["technique"])
    directions = Counter(s["direction"] for s in player_shots if s["direction"])
    widths = Counter(s["width"] for s in player_shots if s["width"])
    court_sides = Counter(s["court_side"] for s in player_shots if s["court_side"])

    serves = [s for s in player_shots if s["is_serve"]]
    serve_types = Counter(s["shot_type"] for s in serves if s["shot_type"])

    attacking = {"smash", "net_kill", "drive"}
    defensive = {"clear", "lift", "block"}
    neutral = {"net_shot", "drop"}

    atk_count = sum(1 for s in player_shots if s["shot_type"] in attacking)
    def_count = sum(1 for s in player_shots if s["shot_type"] in defensive)
    neu_count = sum(1 for s in player_shots if s["shot_type"] in neutral)

    even_shots = [s for s in player_shots if s["court_side"] == "even"]
    odd_shots = [s for s in player_shots if s["court_side"] == "odd"]

    return {
        "total": len(player_shots),
        "shot_types": dict(types.most_common()),
        "techniques": dict(techniques),
        "directions": dict(directions),
        "widths": dict(widths),
        "court_sides": dict(court_sides),
        "serves": dict(serve_types) if serves else {},
        "play_style": {
            "attacking": atk_count,
            "defensive": def_count,
            "neutral": neu_count,
            "attack_ratio": round(atk_count / max(len(player_shots), 1), 2),
        },
        "even_court_types": dict(Counter(s["shot_type"] for s in even_shots if s["shot_type"]).most_common(3)),
        "odd_court_types": dict(Counter(s["shot_type"] for s in odd_shots if s["shot_type"]).most_common(3)),
    }


def rally_analysis(data: dict) -> dict:
    """Analyze rally patterns."""
    rallies = data.get("rallies", [])
    if not rallies:
        return {}

    durations = [r.get("duration_sec", 0) for r in rallies]
    shot_counts = [r.get("num_shots", 0) for r in rallies]
    winners = {"near": 0, "far": 0}
    winning_shots = Counter()
    openings = Counter()

    for rally in rallies:
        winner = rally.get("winner")
        if winner and winner in winners:
            winners[winner] += 1

        shots = rally.get("shots", [])
        if shots:
            last = shots[-1]
            cls = last.get("classification", {})
            wshot = cls.get("shot_type", {})
            if isinstance(wshot, dict):
                wshot = wshot.get("prediction")
            if wshot:
                winning_shots[wshot] += 1

        # Opening pattern (first 3 shot types)
        shot_types = []
        for s in shots[:3]:
            cls = s.get("classification", {})
            st = cls.get("shot_type", {})
            if isinstance(st, dict):
                st = st.get("prediction")
            if st:
                shot_types.append(st)
        if shot_types:
            openings[" → ".join(shot_types)] += 1

    return {
        "total_rallies": len(rallies),
        "avg_duration_sec": round(sum(durations) / max(len(durations), 1), 2),
        "avg_shots_per_rally": round(sum(shot_counts) / max(len(shot_counts), 1), 1),
        "longest_rally_shots": max(shot_counts) if shot_counts else 0,
        "shortest_rally_shots": min(shot_counts) if shot_counts else 0,
        "rally_winners": winners,
        "winning_shots": dict(winning_shots.most_common()),
        "common_openings": dict(openings.most_common(5)),
    }


def generate_insights(near: dict, far: dict, rally: dict, data: dict) -> list:
    """Generate coaching insights."""
    insights = []

    # Fusion quality
    fused_shots = []
    for r in data.get("rallies", []):
        fused_shots.extend(r.get("shots", []))
    confirmed = sum(1 for s in fused_shots if s.get("confidence") == "confirmed")
    total = len(fused_shots)
    if total > 0 and confirmed > 0:
        insights.append(f"Detection confidence: {confirmed}/{total} shots confirmed by both rule-based and AI systems")

    # Serve patterns
    for name, profile in [("Near player", near), ("Far player", far)]:
        serves = profile.get("serves", {})
        if serves:
            dominant = max(serves, key=serves.get)
            insights.append(f"{name} favors {dominant.replace('_', ' ')} ({serves[dominant]} times)")

    # Play style
    for name, profile in [("Near player", near), ("Far player", far)]:
        style = profile.get("play_style", {})
        ratio = style.get("attack_ratio", 0)
        if ratio > 0.4:
            insights.append(f"{name} plays AGGRESSIVELY (attack ratio: {ratio:.0%})")
        elif ratio < 0.2 and profile["total"] > 0:
            insights.append(f"{name} plays DEFENSIVELY (attack ratio: {ratio:.0%})")

    # Direction predictability
    for name, profile in [("Near player", near), ("Far player", far)]:
        dirs = profile.get("directions", {})
        if dirs and profile["total"] > 3:
            total_dir = sum(dirs.values())
            straight_pct = dirs.get("straight", 0) / total_dir
            if straight_pct > 0.8:
                insights.append(f"{name} plays {straight_pct:.0%} STRAIGHT — predictable, opponent can anticipate")
            cross_count = dirs.get("cross", 0)
            body_count = dirs.get("body", 0)
            if cross_count + body_count == 0:
                insights.append(f"{name} never plays cross-court or to body — add variety")

    # Width usage
    for name, profile in [("Near player", near), ("Far player", far)]:
        widths = profile.get("widths", {})
        wide = widths.get("wide", 0)
        if wide > 0:
            insights.append(f"{name} targets sidelines {wide} times — good court coverage attack")

    # Court side patterns
    for name, profile in [("Near player", near), ("Far player", far)]:
        even = profile.get("even_court_types", {})
        odd = profile.get("odd_court_types", {})
        if even and odd:
            even_top = list(even.keys())[0] if even else None
            odd_top = list(odd.keys())[0] if odd else None
            if even_top and odd_top and even_top != odd_top:
                insights.append(f"{name}: {even_top.replace('_',' ')} from even, {odd_top.replace('_',' ')} from odd — varies by side")

    # Rally patterns
    winning = rally.get("winning_shots", {})
    if winning:
        top = max(winning, key=winning.get)
        insights.append(f"Most common rally-ending shot: {top.replace('_', ' ')} ({winning[top]} times)")

    avg = rally.get("avg_shots_per_rally", 0)
    if avg > 0 and avg < 4:
        insights.append(f"Short rallies (avg {avg} shots) — points decided quickly, serves are crucial")
    elif avg > 8:
        insights.append(f"Long rallies (avg {avg} shots) — fitness and patience matter")

    w = rally.get("rally_winners", {})
    if w.get("near", 0) > w.get("far", 0) * 1.5:
        insights.append(f"Near player dominates rallies ({w['near']} vs {w['far']})")
    elif w.get("far", 0) > w.get("near", 0) * 1.5:
        insights.append(f"Far player dominates rallies ({w['far']} vs {w['near']})")

    return insights


def print_summary(data, shots, near, far, rally_stats, insights):
    meta = data.get("metadata", {})

    print(f"\n{'═'*60}")
    print(f"  MATCH ANALYSIS — COACHING SUMMARY")
    print(f"{'═'*60}")

    print(f"\n  Duration: {meta.get('duration_sec', '?')}s")
    print(f"  Sources: {', '.join(meta.get('sources', []))}")
    s = data.get("summary", {})
    print(f"  Rallies: {s.get('total_rallies', '?')} | "
          f"Breaks: {s.get('total_breaks', '?')} | "
          f"Shots: {s.get('total_shots', '?')}")

    cb = s.get("confidence_breakdown", {})
    if cb:
        print(f"  Confidence: {cb.get('confirmed',0)} confirmed, "
              f"{cb.get('rule_only',0)} rule-only, "
              f"{cb.get('ai_only',0)} AI-only")

    for name, profile in [("NEAR PLAYER", near), ("FAR PLAYER", far)]:
        print(f"\n{'─'*60}")
        print(f"  {name}")
        print(f"{'─'*60}")
        if profile["total"] == 0:
            print(f"  No shots recorded")
            continue

        print(f"  Shots: {profile['total']}")

        types = profile.get("shot_types", {})
        if types:
            top = list(types.items())[:4]
            print(f"  Top shots: {', '.join(f'{k.replace(chr(95),chr(32))}({v})' for k,v in top)}")

        tech = profile.get("techniques", {})
        if tech:
            total_t = sum(tech.values())
            fh = tech.get("forehand", 0)
            bh = tech.get("backhand", 0)
            print(f"  Technique: FH {fh} ({fh/max(total_t,1):.0%}) / BH {bh} ({bh/max(total_t,1):.0%})")

        style = profile.get("play_style", {})
        print(f"  Style: ATK {style.get('attacking',0)} / DEF {style.get('defensive',0)} / "
              f"NEU {style.get('neutral',0)} (ratio: {style.get('attack_ratio',0):.0%})")

        dirs = profile.get("directions", {})
        if dirs:
            print(f"  Direction: {', '.join(f'{k}({v})' for k,v in dirs.items())}")

        serves = profile.get("serves", {})
        if serves:
            print(f"  Serves: {', '.join(f'{k.replace(chr(95),chr(32))}({v})' for k,v in serves.items())}")

    print(f"\n{'─'*60}")
    print(f"  RALLY PATTERNS")
    print(f"{'─'*60}")
    print(f"  Avg duration: {rally_stats.get('avg_duration_sec', '?')}s")
    print(f"  Avg shots/rally: {rally_stats.get('avg_shots_per_rally', '?')}")
    print(f"  Longest: {rally_stats.get('longest_rally_shots', '?')} shots")
    w = rally_stats.get("rally_winners", {})
    print(f"  Winners: Near {w.get('near',0)} / Far {w.get('far',0)}")

    openings = rally_stats.get("common_openings", {})
    if openings:
        print(f"  Common openings:")
        for pattern, count in openings.items():
            print(f"    {pattern} (×{count})")

    print(f"\n{'─'*60}")
    print(f"  COACHING INSIGHTS")
    print(f"{'─'*60}")
    for i, insight in enumerate(insights, 1):
        print(f"  {i}. {insight}")

    # Ground truth comparison
    gt = data.get("ground_truth_comparison")
    if gt:
        print(f"\n{'─'*60}")
        print(f"  ACCURACY vs GROUND TRUTH")
        print(f"{'─'*60}")
        rd = gt.get("rally_detection", {})
        print(f"  Rallies: F1={rd.get('frame_f1','?')} "
              f"(GT={rd.get('gt_rallies','?')}, Fused={rd.get('fused_rallies','?')}, "
              f"Confirmed={rd.get('confirmed','?')})")
        sd = gt.get("shot_detection", {})
        print(f"  Shots:   F1={sd.get('f1','?')} P={sd.get('precision','?')} R={sd.get('recall','?')}")
        print(f"           Confirmed={sd.get('confirmed','?')} "
              f"Rule-only={sd.get('rule_only','?')} AI-only={sd.get('ai_only','?')}")
        print(f"           Player accuracy: {sd.get('player_accuracy','?')}")

    print(f"\n{'═'*60}")


def main():
    parser = argparse.ArgumentParser(description="Coaching analytics from match analysis")
    parser.add_argument("--input", required=True, help="match_analysis_final.json")
    parser.add_argument("--json", help="Save structured summary as JSON")
    args = parser.parse_args()

    data = load_analysis(args.input)
    shots = extract_shots(data)

    near = player_profile(shots, "near")
    far = player_profile(shots, "far")
    rally_stats = rally_analysis(data)
    insights = generate_insights(near, far, rally_stats, data)

    print_summary(data, shots, near, far, rally_stats, insights)

    if args.json:
        summary = {
            "near_player": near,
            "far_player": far,
            "rally_analysis": rally_stats,
            "coaching_insights": insights,
        }
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\n  Saved JSON: {args.json}")


if __name__ == "__main__":
    main()
