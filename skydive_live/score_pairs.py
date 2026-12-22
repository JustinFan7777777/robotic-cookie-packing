"""Measure paired episode outcomes from simulator records, including failed runs."""

import argparse
import base64
import csv
import hashlib
import json
import statistics
from pathlib import Path

from analyze_recovery import audit
from compare_tilt import image_differences
from PIL import Image
from run_pairs import inspect_wrist

CASES = [(20020, 1), (20014, 1), (20020, 0), (20034, 1), (20017, 1)]
METHODS = ("direct", "rule", "skydive")
LABEL = {
    "direct": "direct",
    "nominal": "direct",
    "rule": "rule",
    "nominal-rule": "rule",
    "desktop": "skydive",
}


def collect(folder, *, labels=None, threshold=16):
    report = audit(folder)
    rows = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    start = rows[0]

    def events(kind):
        return [r for r in rows if r["kind"] == kind]

    assert start["task"] == "missing-columns"
    if labels is None:
        assert start["profile"] == "slip"
        labels = LABEL
    stopped = rows[-1]["kind"] == "stop"
    if stopped:
        assert len(report["actions"]) == 14 and report["score"] is None
        assert not events("result") and not events("terminal_audit")
    else:
        assert rows[-1]["status"] == "finished" and report["goal"] == 10
    method = labels[start["protocol"]]
    assert (method == "skydive") == (start["operator"] == "Skydive")
    # Preserve auditability of the frozen initial series after adding new pose profiles.
    assert start["adapter"] in {
        "295e5ef15a1b04647b3e04e313aae7ad3e55efbd3d44c1494adc253215d96213",
        hashlib.sha256(Path(__file__).with_name("simulation.py").read_bytes()).hexdigest(),
    }
    assert [f["attempt"] for f in events("perturbation")] == ([1] if start["tilt_pick"] else [])
    terminal = None if stopped else events("terminal_audit")[0]
    metrics = None if stopped else terminal["metrics"]
    if not stopped:
        assert len(events("terminal_audit")) == 1
        assert report["score"] == metrics["new_correct_cookies"]
    first = report["attempts"][0]
    fault_id = first.get("injected_id")
    locations = (
        {}
        if stopped
        else {
            "target": terminal["target_ids"],
            "source": terminal["source_ids"],
            "outside": metrics["outside_cookie_ids"],
        }
    )
    where = [k for k, v in locations.items() if fault_id in v]
    if fault_id is not None and not stopped and not where:
        # The scenario counts a cookie lying flat inside the bin region as present,
        # but the target acceptance check can still reject it (e.g. a 90 degree tilt).
        assert start["task"] == "missing-columns"
        assert any(e["object_id"] == fault_id for e in events("object_audit"))
        where.append("bin_region_uncredited")
    assert len(where) == int(fault_id is not None and not stopped)
    for attempt in report["attempts"]:
        file = folder / f"decision-{attempt['ticket']:02d}-wrist.jpg"
        vote, edges = inspect_wrist(base64.b64encode(file.read_bytes()), threshold)
        attempt["rgb_edges"] = edges
        attempt["rgb_vote"] = vote
        attempt["edge_delta_px"] = max(abs(y - statistics.median(edges)) for y in edges)
        if method.startswith("rule"):
            assert attempt["choice"] == vote
        elif method == "direct":
            assert attempt["choice"] == "carry"
    gate = next(r for r in rows if r.get("gate") == "lift")
    with Image.open(folder / f"decision-{gate['ticket']:02d}-wrist.jpg") as wrist:
        assert wrist.size == (256, 256)
        crop_hash = hashlib.sha256(wrist.crop((64, 64, 192, 192)).tobytes()).hexdigest()
    plan = events("plan")[0]
    report.update(
        method=method,
        condition="stress" if start["tilt_pick"] else "clean",
        first_step=gate["step"],
        first_plan={k: plan[k] for k in ("column", "pick", "place")},
        first_images=gate["images"],
        first_wrist_crop=crop_hash,
        first_state=events("decision_audit")[0]["state_sha256"],
        first_ids=first["raised_ids"],
        first_choice=first["choice"],
        contact_ok=first["tactile_status"] == "ok" and first["tactile_count"] == 5,
        v1_phase=first["v1_phase"],
        actual_phase=first["executed_phase"],
        veto=first.get("approved_veto", first["visual_veto"]) and "return" in first,
        returns=report["actions"].count("return"),
        original_delivered=None
        if stopped
        else len(set(first["raised_ids"]).intersection(terminal["target_ids"])),
        same_ids_regrasped=first.get("next_lift", {}).get("all_recovered", False),
        switched=any("retry" in a and not a["retry"]["same_column"] for a in report["attempts"]),
        fault_id=fault_id,
        fault_endpoint=where[0] if where else None,
        outside=None if stopped else metrics["cookies_outside_containers"],
        contained_success=report["success"]
        and metrics["cookies_outside_containers"] == 0
        and metrics["cookies_in_source"] == metrics["expected_source_count"],
        terminal=terminal,
        reason="decision_budget_exhausted" if stopped else events("result")[0]["reason"],
        mujoco=events("ready")[0]["mujoco"],
        gate_seconds=round(sum(c["wait"] for c in events("accepted")), 3),
    )
    return report


def compare(left, right):
    assert left["condition"] == right["condition"] and left["seed"] == right["seed"]
    checks = {
        k: left[k] == right[k]
        for k in (
            "first_step",
            "first_plan",
            "first_ids",
            "first_state",
            "fault_id",
            "adapter",
            "mujoco",
        )
    }
    physics_match = all(checks.values())
    checks["wrist_crop"] = left["first_wrist_crop"] == right["first_wrist_crop"]
    for camera in ("front", "wrist", "right"):
        checks[camera] = left["first_images"][camera] == right["first_images"][camera]
    return {
        "seed": right["seed"],
        "condition": right["condition"],
        "baseline": left["method"],
        "method": right["method"],
        "checks": checks,
        "matched": physics_match,
        "exact_images": all(checks[c] for c in ("front", "wrist", "right")),
        "win": right["success"] and not left["success"],
        "loss": left["success"] and not right["success"],
        "rescued": physics_match
        and left["method"] == "direct"
        and not left["success"]
        and right["success"]
        and right["veto"]
        and left["actual_phase"] == "move_to_slot",
        "extra_steps": right["steps"] - left["steps"],
    }


def aggregate(runs, pairs):
    counts = {}
    for method in METHODS:
        subset = [r for r in runs if r["condition"] == "stress" and r["method"] == method]
        wins = sum(r["success"] for r in subset)
        counts[method] = {
            "n": len(subset),
            "successes": wins,
            "rate": wins / len(subset),
            "contained_successes": sum(r["contained_success"] for r in subset),
            "mean_score": statistics.mean(r["score"] for r in subset),
            "mean_steps": statistics.mean(r["steps"] for r in subset),
            "mean_returns": statistics.mean(r["returns"] for r in subset),
            "mean_seconds": round(statistics.mean(r["seconds"] for r in subset), 2),
            "mean_gate_seconds": round(statistics.mean(r["gate_seconds"] for r in subset), 2),
            "vetoes": sum(r["veto"] for r in subset),
        }
    comparisons = {}
    for baseline, method in (("direct", "skydive"), ("rule", "skydive"), ("direct", "rule")):
        subset = [
            p
            for p in pairs
            if (p["baseline"], p["method"], p["condition"]) == (baseline, method, "stress")
        ]
        counts_by_pair = {
            key: sum(p[key] for p in subset)
            for key in ("matched", "exact_images", "win", "loss", "rescued")
        }
        counts_by_pair["tie"] = len(subset) - counts_by_pair["win"] - counts_by_pair["loss"]
        if baseline != "direct":
            del counts_by_pair["rescued"]
        comparisons[f"{method}_vs_{baseline}"] = counts_by_pair
    return {"stress": counts, "comparisons": comparisons}


def score(paths):
    cases = {}
    folders = {}
    for path in paths:
        row = collect(path)
        folders[row["run"]] = path
        key = (row["seed"], row["tilt_pick"], row["method"])
        assert key not in cases, f"Duplicate trial {key}"
        cases[key] = row
    expected = [(s, t, m) for s, t in CASES for m in METHODS]
    assert set(cases) == set(expected), set(cases).symmetric_difference(expected)
    runs = [cases[key] for key in expected]
    assert [r["trial"] for r in runs if r["method"] == "skydive"] == list(range(1, 6))
    pairs = []
    for s, t in CASES:
        direct, rule, live = (cases[s, t, m] for m in METHODS)
        for left, right in ((direct, live), (rule, live), (direct, rule)):
            pair = compare(left, right)
            if left["attempts"][0]["ticket"] == right["attempts"][0]["ticket"]:
                pair["jpeg_differences"] = image_differences(
                    folders[left["run"]], folders[right["run"]], left["attempts"][0]["ticket"]
                )
            pairs.append(pair)
    return dict(runs=runs, pairs=pairs, **aggregate(runs, pairs))


def export(report, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    keys = [
        "seed",
        "condition",
        "method",
        "success",
        "contained_success",
        "outside",
        "score",
        "goal",
        "steps",
        "seconds",
        "gate_seconds",
        "returns",
        "first_choice",
        "contact_ok",
        "v1_phase",
        "actual_phase",
        "veto",
        "same_ids_regrasped",
        "switched",
        "original_delivered",
        "fault_id",
        "fault_endpoint",
        "actions",
        "run",
        "first_state",
        "reason",
    ]
    with (output / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in report["runs"]:
            writer.writerow({**row, "actions": " ".join(row["actions"])})
    # These are post hoc action comparisons on the visited states only.
    # They do not estimate a new controller's success rate.
    with (output / "wrist-replay.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(
            ["seed", "condition", "step", "column", "delta_px", "skydive", "rule16", "posthoc20"]
        )
        for row in report["runs"]:
            if row["method"] != "skydive":
                continue
            for a in row["attempts"]:
                table.writerow(
                    [
                        row["seed"],
                        row["condition"],
                        a["step"],
                        a["column"],
                        a["edge_delta_px"],
                        a["choice"],
                        a["rgb_vote"],
                        "return" if a["edge_delta_px"] >= 20 else "carry",
                    ]
                )
    print(json.dumps({k: report[k] for k in ("stress", "comparisons")}, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to keep evidence checks enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    export(score(args.folders), args.output)
