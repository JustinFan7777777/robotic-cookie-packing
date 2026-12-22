"""Audit the three new methods and tabulate paired outcomes without filtering failures."""

import argparse
import csv
import json
import statistics
from pathlib import Path

from compare_tilt import image_differences
from generalization import CASES, THRESHOLDS
from PIL import Image, ImageChops
from score_pairs import collect, compare

LABELS = {"gen16-rule": "rule16", "gen20-rule": "rule20", "gen-live": "skydive"}
METHODS = tuple(LABELS.values())
DESIGN = {s: (i, columns, profile) for i, (s, columns, profile) in enumerate(CASES, 1)}
ADAPTER = "de7e814db5c93d85152ae86f54188e3a5094d2b6a4de529939347fa65fe2037a"


def measure(folder):
    """Validate the injected pose and link each visual vote to its physical consequence."""
    rows = [
        json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()
    ]
    start = rows[0]
    protocol = start["protocol"]
    index, columns, fault = DESIGN[start["seed"]]
    assert start["adapter"] == ADAPTER and start["short_pick"] == 0
    profile = start["profile"]
    diagnostic = profile == "clean" and fault != "clean"
    assert profile == fault or (diagnostic and protocol in THRESHOLDS)
    assert start["tilt_pick"] == int(profile != "clean")
    threshold = THRESHOLDS.get(protocol, 20)
    r = collect(folder, labels=LABELS, threshold=threshold)
    if diagnostic:
        r["condition"] = "diagnostic"
    lifts = [x for x in rows if x["kind"] == "decision_audit"]
    first = r["attempts"][0]
    if profile != "clean":
        assert r["fault_id"] in r["first_ids"]
        ordered = sorted(
            zip(lifts[0]["positions_mm"], r["first_ids"], strict=True),
            key=lambda item: item[0][1],
        )
        assert ordered[first["injected_member"]][1] == r["fault_id"]
    for a, observed in zip(r["attempts"], lifts, strict=True):
        a["state_sha256"] = observed["state_sha256"]
        for limit in (16, 20):
            a[f"rule{limit}"] = "return" if a["edge_delta_px"] >= limit else "carry"
        if protocol in THRESHOLDS:
            assert a[r["method"]] == a["choice"]
    stopped = r["terminal"] is None
    outside = None if stopped else r["terminal"]["metrics"]["outside_cookie_ids"]
    missed = None if stopped else sorted(set(r["first_ids"]).intersection(outside))
    r["benchmark_success"] = r["success"]
    if stopped:
        assert protocol in THRESHOLDS
        # The client exhausted its decisions. No benchmark result exists for this run.
        r.update(success=False, contained_success=False)
    r.update(
        profile=profile,
        index=index,
        intended_column=columns[0],
        picked_column=first["column"],
        first_edge_delta=first["edge_delta_px"],
        edge_rows=first["rgb_edges"],
        first_tilt=first["max_tilt_deg"],
        first_x_mm=first["max_x_offset_mm"],
        first_outside=missed,
        outside_ids=outside,
        blocked_at_lift=len(r["blocked_before_lift"]),
        status="stopped" if stopped else "success" if r["success"] else "failed",
    )
    return r


def split_images(rule_file, live_file):
    """Compare both the displayed crop and all pixels available to the rule."""
    with Image.open(rule_file) as left, Image.open(live_file) as right:
        assert left.size == right.size == (256, 256)
        diff = ImageChops.difference(left, right)

        def delta(region):
            return {
                "max_rgb_delta": max(hi for _, hi in region.getextrema()),
                "different_pixels": sum(
                    n for n, rgb in region.getcolors(65536) if any(rgb)
                ),
            }

        return {
            "full": delta(diff),
            "crop": delta(diff.crop((64, 64, 192, 192))),
            "scan_strips": [
                delta(diff.crop((x - 2, 90, x + 3, 176)))
                for x in (107, 117, 128, 138, 148)
            ],
        }


def paired(rule, live, folders):
    result = compare(rule, live)
    result["both_scored"] = rule["score"] is not None and live["score"] is not None
    result["profile"] = rule["profile"]
    # Both methods can initially return and then disagree on the new wrist frame.
    # Trace the entire prefix to distinguish these cases from a first-grasp veto.
    result["split"] = None
    for a, b in zip(rule["attempts"], live["attempts"], strict=False):
        if a["state_sha256"] != b["state_sha256"] or a["column"] != b["column"]:
            break
        if a["choice"] != b["choice"]:

            def wrist(row, attempt):
                return (
                    folders[row["run"]] / f"decision-{attempt['ticket']:02d}-wrist.jpg"
                )

            result["split"] = {
                "attempt": a["attempt"],
                "step": a["step"],
                "column": a["column"],
                "rule": a["choice"],
                "live": b["choice"],
                "edges": a["rgb_edges"],
                "edge_delta_px": a["edge_delta_px"],
                "same_wrist_jpeg": wrist(rule, a).read_bytes()
                == wrist(live, b).read_bytes(),
                "image_deltas": split_images(wrist(rule, a), wrist(live, b)),
                "live_frame_edges": b["rgb_edges"],
                "live_return_executed": b["approved_veto"] and "return" in b,
            }
            break
    result["rescued"] = bool(
        result["both_scored"]
        and result["win"]
        and result["matched"]
        and live["veto"]
        and live["condition"] == "stress"
    )
    result["veto_at_split"] = bool(
        result["rescued"]
        and result["split"]
        and result["split"]["live_return_executed"]
    )
    result["contained_rescue"] = result["rescued"] and live["contained_success"]
    result["rule_rejected"] = rule["first_choice"] == "return"
    result["live_rejected"] = live["first_choice"] == "return"
    result["rule_run"] = rule["run"]
    result["live_run"] = live["run"]
    ticket = rule["attempts"][0]["ticket"]
    if ticket == live["attempts"][0]["ticket"]:
        result["jpeg_differences"] = image_differences(
            folders[rule["run"]], folders[live["run"]], ticket
        )
    return result


def stats(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    passed = sum(r["success"] for r in rows)
    scored = [r["score"] for r in rows if r["score"] is not None]
    return {
        "n": n,
        "successes": passed,
        "rate": passed / n,
        "contained": sum(r["contained_success"] for r in rows),
        "first_returns": sum(r["first_choice"] == "return" for r in rows),
        "vetoes": sum(r["veto"] for r in rows),
        "scored": len(scored),
        "mean_score": statistics.mean(scored) if scored else None,
        "mean_steps": statistics.mean(r["steps"] for r in rows),
        "mean_returns": statistics.mean(r["returns"] for r in rows),
        "mean_seconds": round(statistics.mean(r["seconds"] for r in rows), 3),
        "mean_gate_seconds": round(statistics.mean(r["gate_seconds"] for r in rows), 3),
    }


def success_table(runs, complete):
    """Select the same seeds for all methods, including the scored-only sensitivity check."""
    selected = set(complete)
    groups = {s: {} for s in selected}
    for r in runs:
        if r["seed"] not in selected or r["condition"] == "diagnostic":
            continue
        group = groups[r["seed"]]
        assert r["method"] not in group
        group[r["method"]] = r
    assert all(set(g) == set(METHODS) for g in groups.values())
    stress = [s for s in DESIGN if s in selected and DESIGN[s][2] != "clean"]
    subsets = {
        "stress": stress,
        "clean": [s for s in DESIGN if s in selected and DESIGN[s][2] == "clean"],
        "all": [s for s in DESIGN if s in selected],
        "stress_all_scored": [
            s for s in stress if all(r["score"] is not None for r in groups[s].values())
        ],
    }
    for profile in ("reference", "slide", "offset", "reverse"):
        subsets[profile] = [s for s in stress if DESIGN[s][2] == profile]
    # Descriptive breakdown by the scheduled first column. Each seed has its own layout.
    for column in ("C", "D"):
        subsets[f"stress_start_{column}"] = [
            s for s in stress if DESIGN[s][1][0] == column
        ]
    rows = []
    for name, seeds in subsets.items():
        if not seeds:
            continue
        for method in METHODS:
            totals = stats([groups[s][method] for s in seeds])
            rows.append(
                {
                    "subset": name,
                    "method": method,
                    **totals,
                    "contained_rate": totals["contained"] / len(seeds),
                    "seeds": seeds,
                }
            )
    return rows


def summary(pairs):
    return {
        "n": len(pairs),
        "ties": sum(not p["win"] and not p["loss"] for p in pairs),
        **{
            key: sum(p[key] for p in pairs)
            for key in (
                "win",
                "loss",
                "matched",
                "rescued",
                "contained_rescue",
                "veto_at_split",
            )
        },
        "rescue_seeds": [p["seed"] for p in pairs if p["rescued"]],
        "loss_seeds": [p["seed"] for p in pairs if p["loss"]],
    }


def score(paths, *, partial=False):
    cases, folders, extras = {}, {}, {}
    for path in paths:
        r = measure(path)
        folders[r["run"]] = path
        key = r["seed"], r["method"]
        target = extras if r["condition"] == "diagnostic" else cases
        assert key not in target, f"Duplicate run {key}"
        target[key] = r
    expected = [(s, m) for s in DESIGN for m in METHODS]
    missing = [k for k in expected if k not in cases]
    if not partial:
        assert not missing, missing
    runs = [cases[key] for key in expected if key in cases]
    live_runs = sorted(
        [r for r in runs if r["method"] == "skydive"], key=lambda r: r["run"]
    )
    assert [r["index"] for r in live_runs] == list(range(1, len(live_runs) + 1))
    # Trial numbers are local to each launch. The frozen seed sequence spans all launches.
    for i, r in enumerate(live_runs):
        assert r["trial"] == 1 or (
            i > 0 and r["trial"] == live_runs[i - 1]["trial"] + 1
        )
    complete = [s for s in DESIGN if all((s, m) in cases for m in METHODS)]
    pairs = [
        paired(cases[s, m], cases[s, "skydive"], folders)
        for s in complete
        for m in METHODS[:2]
    ]
    for key, r in extras.items():
        parent = cases[key]
        r.update(
            disturbed_run=parent["run"],
            same_actions=r["actions"] == parent["actions"],
            same_initial_plan=r["first_plan"] == parent["first_plan"],
        )
    return {
        "missing": missing,
        "complete_seeds": complete,
        "success_table": success_table(runs, complete),
        "runs": runs,
        "pairs": pairs,
        "diagnostics": list(extras.values()),
        "counts": {
            c: {
                m: stats(
                    [
                        r
                        for r in runs
                        if r["seed"] in complete
                        and r["method"] == m
                        and r["condition"] == c
                    ]
                )
                for m in METHODS
            }
            for c in ("stress", "clean")
        },
        "vs_rule": {
            m: summary(
                [p for p in pairs if p["baseline"] == m and p["condition"] == "stress"]
            )
            for m in METHODS[:2]
        },
    }


def save_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: (" ".join(map(str, v)) if isinstance(v, list) else v)
                    for k, v in row.items()
                }
            )


def export(data, out):
    out.mkdir(exist_ok=True, parents=True)
    (out / "comparison.json").write_text(json.dumps(data, indent=2) + "\n")
    save_csv(
        out / "success-rates.csv",
        data["success_table"],
        [
            "subset",
            "method",
            "successes",
            "n",
            "rate",
            "contained",
            "contained_rate",
            "scored",
            "mean_score",
            "mean_steps",
            "mean_returns",
            "mean_seconds",
            "mean_gate_seconds",
            "seeds",
        ],
    )
    fields = [
        "index",
        "seed",
        "profile",
        "method",
        "condition",
        "status",
        "benchmark_success",
        "success",
        "score",
        "goal",
        "contained_success",
        "steps",
        "seconds",
        "gate_seconds",
        "first_choice",
        "first_edge_delta",
        "edge_rows",
        "first_x_mm",
        "first_tilt",
        "veto",
        "returns",
        "original_delivered",
        "same_ids_regrasped",
        "switched",
        "fault_id",
        "fault_endpoint",
        "outside_ids",
        "first_outside",
        "actions",
        "first_state",
        "run",
        "reason",
    ]
    save_csv(out / "trials.csv", data["runs"], fields)
    save_csv(
        out / "diagnostics.csv",
        data["diagnostics"],
        [*fields, "disturbed_run", "same_actions", "same_initial_plan"],
    )
    save_csv(
        out / "pairs.csv",
        data["pairs"],
        [
            "seed",
            "profile",
            "condition",
            "baseline",
            "both_scored",
            "veto_at_split",
            "matched",
            "exact_images",
            "rule_rejected",
            "live_rejected",
            "win",
            "loss",
            "rescued",
            "contained_rescue",
            "extra_steps",
            "rule_run",
            "live_run",
        ],
    )
    print(json.dumps({"counts": data["counts"], "vs_rule": data["vs_rule"]}, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O. This scorer requires assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Report only complete matched sets and list missing episodes.",
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    export(score(args.folders, partial=args.partial), args.output)
