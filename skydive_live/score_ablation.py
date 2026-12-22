"""Rebuild ablation outcomes and paired checks from original per-episode records."""

import argparse
import base64
import csv
import hashlib
import json
import statistics
from collections import Counter

from ablation import (
    COLUMNS,
    D_SEEDS,
    LIVE,
    LOGS,
    METHODS,
    ORIGINAL,
    OUT,
    PREVIOUS,
    PRIMARY,
    ROOT,
    TASKS,
    Script,
    foreground,
    level,
)
from analyze_recovery import audit
from PIL import Image, ImageChops, ImageStat
from run_ablation import history, source
from run_pairs import inspect_wrist


def sha(data):
    return hashlib.sha256(data).hexdigest()


def frozen():
    for line in (OUT / "frozen.sha256").read_text().splitlines():
        fingerprint, rel = line.split("  ", 1)
        assert sha((ROOT.parent / rel).read_bytes()) == fingerprint, rel


def registry(complete=True):
    """Assign each physical attempt once, including the historical operator repeats."""
    archive = json.loads((PREVIOUS / "comparison.json").read_text())
    items = {}
    for r in archive["runs"] + archive["diagnostics"]:
        seed, p, m = r["seed"], r["profile"], r["method"]
        if r["condition"] == "diagnostic" and seed not in D_SEEDS:
            continue
        if seed in D_SEEDS and m == "skydive":
            m = "original_live"
        key = (m, seed, p)
        assert key not in items and key not in TASKS
        items[key] = LOGS / r["run"]
    assert len(items) == 34
    live_done, skipped, new = [], [], set()
    for key, status, folder in history():
        m, seed, p = key
        if status not in {"finished", "limit"}:
            skipped.append(
                {
                    "run": folder.name,
                    "method": m,
                    "seed": seed,
                    "profile": p,
                    "status": status,
                }
            )
            continue
        assert key not in new
        new.add(key)
        if m == "skydive":
            live_done.append((seed, p))
            assert (seed, p) in LIVE
        else:
            assert key in TASKS
        assert key not in items
        items[key] = folder
    assert live_done == LIVE[: len(live_done)]
    if complete:
        assert not any(x["status"] == "active" for x in skipped)
        assert new == set(TASKS) | {("skydive", s, p) for s, p in LIVE}
        assert len(items) == len(set(items.values())) == 94
    return items, skipped


def measure(folder, key):
    label, seed, profile = key
    method = "skydive" if label == "original_live" else label
    rows = [
        json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()
    ]
    head = rows[0]
    assert (
        head["task"] == "missing-columns" and head["short_pick"] == 0 and head["record"]
    )
    assert head["seed"] == seed and head["profile"] == profile
    assert head["tilt_pick"] == int(profile != "clean")
    new = head["protocol"].startswith("abl-")
    if new:
        assert head["protocol"] == "abl-" + method
        assert head["design"] == sha((ROOT / "ablation.py").read_bytes())
    else:
        assert (
            head["protocol"]
            == {"rule16": "gen16-rule", "rule20": "gen20-rule", "skydive": "gen-live"}[
                method
            ]
        )
    assert (head["operator"] == "Skydive") == (method == "skydive")
    assert head["adapter"] == sha(source(profile))

    def events(kind):
        return [x for x in rows if x["kind"] == kind]

    r = audit(folder)
    limit = events("limit")
    if r["score"] is None:
        assert limit or (
            method == "rule20" and seed == 20120 and rows[-1]["kind"] == "stop"
        )
        assert not events("result") and not events("terminal_audit")
        metrics = terminal = None
    else:
        assert not limit and r["goal"] == 10
        (terminal,) = events("terminal_audit")
        metrics = terminal["metrics"]
        assert metrics["new_correct_cookies"] == r["score"]
        assert not r["success"] or r["score"] == 10
    assert len(r["actions"]) <= 14
    success = bool(r["success"])
    contained = (
        success
        and not metrics["outside_cookie_ids"]
        and metrics["cookies_in_source"] == metrics["expected_source_count"]
    )
    flags = events("perturbation")
    assert [x["attempt"] for x in flags] == ([1] if profile != "clean" else [])
    attempts = r["attempts"]
    assert attempts
    first = attempts[0]
    gates = {g["ticket"]: g for g in events("frame") if g.get("gate")}
    checks = events("decision_audit")
    for a, check in zip(attempts, checks, strict=True):
        jpg = base64.b64encode(
            (folder / f"decision-{a['ticket']:02d}-wrist.jpg").read_bytes()
        )
        a["state"] = check["state_sha256"]
        a["foreground_vote"], a["foreground_rows"] = foreground(jpg)
        a["raw_vote"], a["raw_rows"] = inspect_wrist(jpg, 16)
        a["raw20_vote"] = inspect_wrist(jpg, 20)[0]
        a["wrist"] = gates[a["ticket"]]["images"]["wrist"]
    if method != "skydive":
        policy = Script(method, COLUMNS[seed])
        for x in events("accepted"):
            ticket = x["ticket"]
            if gates[ticket]["gate"] == "pick":
                expected = policy.pick()
            else:
                wrist = base64.b64encode(
                    (folder / f"decision-{ticket:02d}-wrist.jpg").read_bytes()
                )
                expected = policy.inspect(wrist)[0]
            assert expected == x["choice"], (folder.name, ticket, expected, x)
    if flags:
        f = flags[0]
        ordered = sorted(
            zip(checks[0]["positions_mm"], checks[0]["ids"], strict=True),
            key=lambda x: x[0][1],
        )
        assert ordered[f["member"]][1] == f["object_id"]
    fault = flags[0]["object_id"] if flags else None
    final_location = None
    if terminal is not None and fault is not None:
        final_location = (
            "source"
            if fault in terminal["source_ids"]
            else "target"
            if fault in terminal["target_ids"]
            else "outside"
            if fault in metrics["outside_cookie_ids"]
            else "uncredited"
        )
    plan = events("plan")[0]
    # The simulator sends frames at phase transitions and on a wall-clock timer.
    # Match all recorded phase events, then compare positions at shared camera ticks.
    prefix = {
        x["step"]: (x["phase"], x.get("column"), x.get("tcp"))
        for x in events("frame")
        if x["step"] < first["step"] - 3
    }
    transitions = [
        {k: v for k, v in x.items() if k != "elapsed"}
        for x in events("phase")
        if x["step"] < first["step"] - 3
    ]
    reason = (
        events("result")[0]["reason"]
        if metrics
        else (limit[0]["reason"] if limit else "decision_budget")
    )
    r.update(
        method=method,
        new=new,
        profile=profile,
        level=level(profile),
        status="limit" if not metrics else "success" if success else "failed",
        success=success,
        contained=contained,
        reason=reason,
        first_choice=first["choice"],
        first_column=first["column"],
        first_step=first["step"],
        first_ids=first["raised_ids"],
        first_state=first["state"],
        first_plan=[plan[k] for k in ("column", "pick", "place")],
        first_tilt=first["max_tilt_deg"],
        first_x=first["max_x_offset_mm"],
        first_veto=bool(first.get("approved_veto") and "return" in first),
        pre_motion=sha(json.dumps(transitions, sort_keys=True).encode()),
        prefix_frames=prefix,
        before_pose=flags[0]["before"] if flags else None,
        adapter=head["adapter"],
        mujoco=events("ready")[0]["mujoco"],
        returns=r["actions"].count("return"),
        physical_returns=len(events("return_audit")),
        first_delivered=len(set(first["raised_ids"]) & set(terminal["target_ids"]))
        if metrics
        else None,
        outside_ids=metrics["outside_cookie_ids"] if metrics else None,
        fault_id=fault,
        fault_location=final_location,
        final_tilt=terminal["tilt_deg"][fault]
        if metrics and fault is not None
        else None,
    )
    return r


def write_table(path, values, columns):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in values:
            writer.writerow(
                {
                    k: " ".join(map(str, v)) if isinstance(v, list) else v
                    for k, v in row.items()
                }
            )


def aggregate(rows):
    n = len(rows)
    assert len({r["run"] for r in rows}) == n
    return {
        "n": n,
        "successes": sum(x["success"] for x in rows),
        "contained": sum(x["contained"] for x in rows),
        "scored": sum(r["score"] is not None for r in rows),
        "vetoes": sum(x["first_veto"] for x in rows),
        "first_returns": sum(x["first_choice"] == "return" for x in rows),
        "mean_returns": statistics.mean(r["returns"] for r in rows),
        "mean_steps": statistics.mean(x["steps"] for x in rows),
        "mean_seconds": round(statistics.mean(x["seconds"] for x in rows), 3),
    }


def panel(records, original=False):
    result = {}
    for seed, p in ORIGINAL if original else PRIMARY:
        group = {}
        for method in METHODS:
            label = (
                "original_live"
                if original and seed in D_SEEDS and method == "skydive"
                else method
            )
            if (label, seed, p) not in records:
                break
            group[method] = records[label, seed, p]
        if len(group) == len(METHODS):
            result[seed, p] = group
    return result


def pixel_agreement(a, b):
    """Check render drift separately from state equality at the first lift."""

    def wrist(row):
        ticket = row["attempts"][0]["ticket"]
        path = LOGS / row["run"] / f"decision-{ticket:02d}-wrist.jpg"
        with Image.open(path) as image:
            return image.convert("RGB")

    delta = ImageChops.difference(wrist(a), wrist(b))
    center = delta.crop((64, 64, 192, 192))
    strips = [delta.crop((x - 2, 90, x + 3, 176)) for x in (107, 117, 128, 138, 148)]
    return {
        "wrist_same": delta.getbbox() is None,
        "center_same": center.getbbox() is None,
        "center_mae_255": round(statistics.mean(ImageStat.Stat(center).mean), 8),
        "strips_same": all(im.getbbox() is None for im in strips),
        "same_rule_votes": all(
            a["attempts"][0][k] == b["attempts"][0][k]
            for k in ("raw_vote", "raw20_vote", "foreground_vote")
        ),
    }


def summarize(records):
    summaries, comparisons, assignments = [], [], []
    for name, original in (("matched", False), ("previous", True)):
        groups = panel(records, original)
        for (seed, p), group in groups.items():
            reference = group["skydive"]
            for method, row in group.items():
                assignments.append(
                    {
                        "panel": name,
                        "seed": seed,
                        "profile": p,
                        "method": method,
                        "run": row["run"],
                    }
                )
                if method == "skydive":
                    continue
                match = all(
                    row[k] == reference[k]
                    for k in (
                        "adapter",
                        "mujoco",
                        "first_plan",
                        "first_ids",
                        "first_state",
                        "first_step",
                        "pre_motion",
                    )
                )
                a, b = row["success"], reference["success"]
                comparisons.append(
                    {
                        "panel": name,
                        "seed": seed,
                        "profile": p,
                        "level": level(p),
                        "method": method,
                        "matched": match,
                        "score_pair": row["score"] is not None
                        and reference["score"] is not None,
                        "win": b and not a,
                        "loss": a and not b,
                        "same_actions": reference["actions"] == row["actions"],
                        "first_equal": row["first_choice"] == reference["first_choice"],
                        "step_delta": reference["steps"] - row["steps"],
                        "live_run": reference["run"],
                        "baseline_run": row["run"],
                        **pixel_agreement(row, reference),
                    }
                )
        subsets = {
            l: [g for (s, p), g in groups.items() if level(p) == l]
            for l in ("clean", "mild", "severe")
        }
        subsets["all"] = list(groups.values())
        if original:
            subsets["severe_all_scored"] = [
                g
                for g in subsets["severe"]
                if all(r["score"] is not None for r in g.values())
            ]
        for l, blocks in subsets.items():
            if not blocks:
                continue
            for method in METHODS:
                summaries.append(
                    dict(
                        panel=name,
                        level=l,
                        method=method,
                        **aggregate([g[method] for g in blocks]),
                    )
                )
    return summaries, comparisons, assignments


def export(destination, partial=False):
    frozen()
    registry_rows, skipped = registry(not partial)
    data = {k: measure(folder, k) for k, folder in registry_rows.items()}
    summaries, comparisons, assignments = summarize(data)
    within = []
    for seed in D_SEEDS:
        group = [r for (method, s, p), r in data.items() if s == seed]

        def distinct(key, rows=group):
            return len({json.dumps(r[key]) for r in rows if r[key] is not None})

        common = set.intersection(*(set(r["prefix_frames"]) for r in group))
        mismatch = [
            t
            for t in common
            if len({json.dumps(r["prefix_frames"][t]) for r in group}) > 1
        ]

        within.append(
            {
                "seed": seed,
                "runs": len(group),
                "plans": distinct("first_plan"),
                "phase_histories": distinct("pre_motion"),
                "shared_camera_steps": len(common),
                "mismatched_steps": len(mismatch),
                "first_objects": distinct("first_ids"),
                "pre_injection_poses": distinct("before_pose"),
            }
        )
    if not partial:
        assert len(comparisons) == 88 and len(assignments) == 110
    destination.mkdir(parents=True, exist_ok=True)
    records = list(data.values())
    (destination / "comparison.json").write_text(
        json.dumps(
            {
                "runs": records,
                "summary": summaries,
                "pairs": comparisons,
                "assignments": assignments,
                "within_seed": within,
                "excluded": skipped,
            },
            indent=2,
        )
        + "\n"
    )
    write_table(
        destination / "trials.csv",
        records,
        [
            "seed",
            "profile",
            "level",
            "method",
            "new",
            "status",
            "score",
            "success",
            "contained",
            "first_column",
            "first_choice",
            "first_tilt",
            "first_x",
            "returns",
            "physical_returns",
            "steps",
            "seconds",
            "actions",
            "first_delivered",
            "outside_ids",
            "fault_id",
            "fault_location",
            "final_tilt",
            "reason",
            "first_state",
            "run",
        ],
    )
    for filename, table in (
        ("rates", summaries),
        ("pairs", comparisons),
        ("assignments", assignments),
        ("matching", within),
    ):
        if table:
            write_table(destination / f"{filename}.csv", table, list(table[0]))
    print(
        len(data),
        "traces",
        len(comparisons),
        "paired comparisons",
        sum(p["matched"] for p in comparisons),
        "matched",
    )
    print("Excluded", Counter(r["status"] for r in skipped))
    for row in summaries:
        print(
            row["panel"],
            row["level"],
            row["method"],
            row["successes"],
            "/",
            row["n"],
            "contained",
            row["contained"],
            "first returns",
            row["first_returns"],
            "steps",
            round(row["mean_steps"], 2),
        )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    export(OUT / "analysis" if not args.partial else OUT / "progress", args.partial)
