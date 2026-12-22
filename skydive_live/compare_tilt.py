"""Audit paired A3 lift trials and summarize the consequences of the visual decision."""

import argparse
import json
from pathlib import Path

from analyze_recovery import audit
from PIL import Image, ImageChops


def evidence(folder):
    summary = audit(folder)
    rows = [json.loads(s) for s in (folder / "trace.jsonl").read_text().splitlines()]
    assert rows[0]["study"] == "tilt" and rows[0]["short_pick"] == 0
    assert rows[0]["task"] == "missing-columns" and rows[0]["seed"] == 20000
    assert not any(r["kind"] == "tilt_skipped" for r in rows)
    assert sum(r["kind"] == "perturbation" for r in rows) == int(bool(summary["tilt_pick"]))
    for lift in summary["attempts"]:
        lift["realigned_same_ids"] = False
        lift["corrected"] = False
        if not lift["visual_veto"] or "next_lift" not in lift:
            continue
        retry = next(x for x in summary["attempts"] if x["attempt"] == lift["next_lift"]["attempt"])
        lift["realigned_same_ids"] = (
            lift["retry"]["same_column"]
            and lift["retry"]["same_rows"]
            and not lift["retry"]["blocked"]
            and lift["return"]["max_tilt_deg"] <= 25
            and retry["raised_ids"] == lift["raised_ids"]
            and retry["max_tilt_deg"] <= 25
        )
        lift["corrected"] = (
            lift["realigned_same_ids"]
            and retry["outcome"] == "correct_carry"
            and retry["executed_phase"] == "move_to_slot"
        )
    return summary, rows


def image_differences(folder, other, tickets):
    """Keep every hash mismatch and quantify it at the saved JPEG resolution."""
    differences = []
    for ticket in range(1, tickets + 1):
        for file in sorted(folder.glob(f"decision-{ticket:02d}-*.jpg")):
            alt = other / file.name
            if file.read_bytes() != alt.read_bytes():
                with Image.open(file) as a, Image.open(alt) as b:
                    assert a.size == b.size and a.mode == b.mode == "RGB"
                    delta = ImageChops.difference(a, b)
                    differences.append(
                        {
                            "file": file.name,
                            "max_abs_rgb": max(hi for lo, hi in delta.getextrema()),
                            "changed_pixels": sum(
                                n for n, color in delta.getcolors(a.width * a.height) if any(color)
                            ),
                            "total_pixels": a.width * a.height,
                        }
                    )
    return differences


def match(live, scripted, live_path, scripted_path):
    """Check the whole observed prefix up to the first perturbed lift."""
    actual, rows = live
    base, other = scripted
    n = actual["tilt_pick"]
    assert n and n == base["tilt_pick"] and actual["adapter"] == base["adapter"]
    assert actual["operator_label"] == "Skydive" and base["operator_label"] == "UI test"
    assert base["actions"] == ["A", "carry", "C", "carry"]

    def prefix(trial, trace):
        choice = next(a for a in trial["attempts"] if a["perturbed"])
        observed = [r for r in trace if r.get("gate") and r["ticket"] <= choice["ticket"]]
        assert observed[-1]["gate"] == "lift" and observed[-1]["step"] == choice["step"]
        assert choice["injected_id"] in choice["outliers"]
        context = {
            "images": [g["images"] for g in observed],
            "plans": [
                (r["pick"], r["place"])
                for r in trace
                if r["kind"] == "plan" and r["step"] <= choice["step"]
            ],
            "previous_actions": trial["actions"][: choice["ticket"] - 1],
            "contact": [choice["tactile_status"], choice["tactile_count"]],
            "controller": choice["v1_phase"],
            "step": choice["step"],
            "ids": choice["raised_ids"],
            "angles": next(
                r["angles_deg"]
                for r in trace
                if r["kind"] == "decision_audit" and r["step"] == choice["step"]
            ),
        }
        return choice, context

    a, x = prefix(actual, rows)
    b, y = prefix(base, other)
    diffs = image_differences(live_path, scripted_path, a["ticket"])
    for i, (one, two) in enumerate(zip(x["images"], y["images"], strict=True), 1):
        assert one.keys() == two.keys()
        for cam in one:
            if one[cam] != two[cam]:
                assert any(d["file"] == f"decision-{i:02d}-{cam}.jpg" for d in diffs)
        # Compare all primary views exactly. Report right-thumbnail differences separately.
        one.pop("right")
        two.pop("right")
    assert x == y, [key for key in x if x[key] != y[key]]
    return {
        "perturbed_attempt": n,
        "live": actual["run"],
        "scripted": base["run"],
        "identical_primary_gate_images": sum(map(len, x["images"])),
        "right_thumbnail_differences": diffs,
        "wrist_base64_sha256": x["images"][-1]["wrist"],
        "step": a["step"],
        "column": a["column"],
        "max_deg": a["max_tilt_deg"],
        "tactile": x["contact"],
        "v1_phase": x["controller"],
        "live_branch": a["executed_phase"],
        "scripted_branch": b["executed_phase"],
        "realigned_same_ids": a["realigned_same_ids"],
        "same_objects_corrected_and_carried": a["corrected"],
        "live_score": actual["score"],
        "scripted_score": base["score"],
        "extra_steps": actual["steps"] - base["steps"],
    }


def compare(live_paths, base_paths):
    live = [evidence(f) for f in live_paths]
    base = [evidence(f) for f in base_paths]
    assert [s["tilt_pick"] for s, _ in live] == [1, 2, 0]
    assert [s["trial"] for s, _ in live] == [1, 2, 3]
    assert [s["tilt_pick"] for s, _ in base] == [1, 2]
    assert all(s["operator_label"] == "Skydive" for s, _ in live)
    assert len({s["adapter"] for s, _ in live + base}) == 1
    pairs = [match(live[i], base[i], live_paths[i], base_paths[i]) for i in range(2)]
    lifts = [a for s, _ in live for a in s["attempts"]]
    return {
        "pairs": pairs,
        "live_only": {
            "lifts": len(lifts),
            "detected": sum(a["outcome"] == "detected" for a in lifts),
            "missed": sum(a["outcome"] == "missed" for a in lifts),
            "aligned_carries": sum(a["outcome"] == "correct_carry" for a in lifts),
            "unnecessary_returns": sum(a["outcome"] == "unnecessary_return" for a in lifts),
            "visual_vetoes": sum(a["visual_veto"] for a in lifts),
            "realigned_same_ids": sum(a["realigned_same_ids"] for a in lifts),
            "corrected_and_carried": sum(a["corrected"] for a in lifts),
            "robust_at_alternate_thresholds": all(
                a["robust_ids"] and a["robust_tilt"] for a in lifts
            ),
        },
        "runs": [s for s, _ in live + base],
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, nargs=3, required=True)
    parser.add_argument("--baseline", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.live, args.baseline), indent=2))
