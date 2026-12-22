"""Audit a paired, blinded A3 study. Rebuild each scripted decision and recovery path."""

import argparse
import base64
import hashlib
import json
import statistics

from ablation import foreground
from analyze_recovery import audit
from score_ablation import write_table
from secondary import (
    CASES,
    COLUMNS,
    FIRST,
    LIVE,
    METHODS,
    OUT,
    SECOND,
    freeze,
    history,
    make_policy,
    source,
)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def registry(complete=True):
    runs, exclusions = {}, []
    for key, status, p in history():
        m, s, l = key
        assert m in METHODS and (s, l) in LIVE
        if status not in ("finished", "limit"):
            exclusions.append(
                {"run": p.name, "status": status, "method": m, "seed": s, "profile": l}
            )
            continue
        assert key not in runs, key
        runs[key] = p
    for m in METHODS:
        actual = [(s, l) for k, s, l in runs if k == m]
        assert actual == LIVE[: len(actual)], (m, actual)
    if complete:
        assert len(set(runs.values())) == len(runs) == len(METHODS) * len(LIVE)
        assert all(x["status"] != "active" for x in exclusions)
    return runs, exclusions


def measure(key, p):
    m, s, l = key
    double = l != "single"
    trace = [json.loads(x) for x in (p / "trace.jsonl").read_text().splitlines()]
    h = trace[0]
    assert (h["seed"], h["profile"], h["protocol"]) == (s, l, "sec-" + m)
    assert (
        h["task"] == "missing-columns"
        and h["short_pick"] == 0
        and h["tilt_pick"] == 1
        and h["record"]
    )
    assert h["adapter"] == sha(source()) and h["design"] == sha(
        (OUT / "frozen.sha256").read_bytes()
    )
    assert h["operator"] == ("Skydive" if m == "skydive" else "UI test")
    schedule = {1: ("primary", FIRST)}
    if double:
        schedule[3] = (l, SECOND[l])
    r = audit(p, scheduled_poses=schedule)

    def ev(kind):
        return [x for x in trace if x["kind"] == kind]

    def indexed(kind):
        v = ev(kind)
        result = {x["attempt"]: x for x in v}
        assert len(v) == len(result)
        return result

    limits = ev("limit")
    assert len(r["actions"]) <= 14
    if r["score"] is not None:
        assert not limits and r["goal"] == 10
        assert r["score"] == ev("terminal_audit")[0]["metrics"]["new_correct_cookies"]
        assert not r["success"] or r["score"] == 10
    else:
        assert limits and not ev("result")
    checks = indexed("decision_audit")
    marks = indexed("checkpoint")
    faults = indexed("perturbation")
    skips = indexed("tilt_skipped")
    assert set(faults) <= set(schedule)
    assert set(faults).isdisjoint(skips)
    assert set(faults) | set(skips) == {k for k, v in marks.items() if v["applied"]}
    assert set(marks) <= {1, 3}
    plan = ev("plan")
    frames = {x["ticket"]: x for x in ev("frame") if x.get("gate")}
    policy = make_policy(m, COLUMNS[s]) if m != "skydive" else None
    for event in ev("accepted"):
        if policy is None:
            break
        ticket = event["ticket"]
        if frames[ticket]["gate"] == "pick":
            expected = policy.pick()
        else:
            jpg = base64.b64encode(
                (p / f"decision-{ticket:02d}-wrist.jpg").read_bytes()
            )
            expected = policy.inspect(jpg)[0]
        assert expected == event["choice"], (p, expected, event)
    records = {a["attempt"]: a for a in r["attempts"]}
    for i, a in records.items():
        k = a["ticket"]
        jpg = base64.b64encode((p / f"decision-{k:02d}-wrist.jpg").read_bytes())
        a["foreground_vote"], a["edge_rows"] = foreground(jpg)
        a["state"] = checks[i]["state_sha256"]
        a["wrist"] = frames[k]["images"]["wrist"]
        a["plan"] = [plan[i - 1][q] for q in ("step", "column", "pick", "place")]
        if i in faults:
            f = faults[i]
            assert f["step"] == marks[i]["step"]
            assert f["attempt"] == i
            assert f["object_id"] in checks[i]["ids"]
        if i in (1, 3):
            assert marks[i]["step"] + 3 == a["step"]
            assert marks[i]["column"] == a["column"]
    if 3 in marks:
        v = marks[3]
        previous = [x for x in ev("return_audit") if x["step"] < v["step"]]
        earlier = [plan[x["attempt"] - 1]["column"] for x in previous]
        assert v["prior_returns"] == earlier
        assert v["eligible"] == (
            len(earlier) == 2 and earlier[0] == earlier[1] != v["column"]
        )
        assert v["applied"] == (v["eligible"] and double)
    terminal = next(iter(ev("terminal_audit")), None)
    metrics = terminal["metrics"] if terminal else None
    outside = metrics["outside_cookie_ids"] if metrics else None
    contained = bool(
        r["success"]
        and not outside
        and metrics["cookies_in_source"] == metrics["expected_source_count"]
    )
    a = records.get(3, {})
    first = records.get(1, {})
    fault = faults.get(3, {}).get("object_id")

    def location(i):
        if i is None or not terminal:
            return None
        if i in terminal["target_ids"]:
            return "target"
        if i in terminal["source_ids"]:
            return "source"
        return "outside" if i in outside else "uncredited"

    prefix = ()
    if 3 in marks:
        stop = marks[3]["step"]
        prefix = [
            {k: v for k, v in x.items() if k not in ("elapsed", "wait")}
            for x in trace
            if x["kind"]
            in (
                "phase",
                "plan",
                "accepted",
                "controller",
                "tactile",
                "decision_audit",
                "return_audit",
            )
            and x.get("step", -1) < stop
        ]
    r.update(
        method=m,
        profile=l,
        condition="double" if double else "single",
        status="limit" if limits else "success" if r["success"] else "failed",
        reason=limits[0]["reason"] if limits else ev("result")[0]["reason"],
        success=bool(r["success"]),
        contained=contained,
        outside_ids=outside,
        returns=r["actions"].count("return"),
        executed_returns=len(ev("return_audit")),
        first_state=first.get("state"),
        first_choice=first.get("choice"),
        eligible=bool(marks.get(3, {}).get("eligible") and a),
        exposed=bool(3 in faults and a),
        third_column=a.get("column"),
        third_step=a.get("step"),
        third_ids=a.get("raised_ids"),
        third_state=a.get("state"),
        third_plan=a.get("plan"),
        third_choice=a.get("choice"),
        third_tilt=a.get("max_tilt_deg"),
        third_contact=a.get("tactile_status"),
        third_native=a.get("v1_phase"),
        third_rows=a.get("edge_rows"),
        third_vote=a.get("foreground_vote"),
        override=bool(a.get("approved_veto") and "return" in a),
        replacement_delivered=len(set(a["raised_ids"]) & set(terminal["target_ids"]))
        if a and terminal
        else None,
        object_id=fault,
        object_location=location(fault),
        object_tilt=terminal["tilt_deg"][fault]
        if terminal and fault is not None
        else None,
        before_first=marks.get(1, {}).get("state_sha256"),
        before_third=marks.get(3, {}).get("state_sha256"),
        prefix=sha(json.dumps(prefix, sort_keys=True).encode()) if prefix else None,
        faults=list(faults.values()),
        skipped=list(skips.values()),
        mujoco=ev("ready")[0]["mujoco"],
    )
    return r


def same(rows, keys):
    return all(
        rows[0][k] is not None and all(r[k] == rows[0][k] for r in rows) for k in keys
    )


def compare(group):
    a = group["skydive"]
    rows = list(group.values())
    initial = same(rows, ["adapter", "mujoco", "before_first", "first_state"])
    prefix = (
        initial
        and all(x["eligible"] for x in rows)
        and same(rows, ["prefix", "before_third", "third_plan", "third_ids"])
    )
    matched = prefix and same(rows, ["third_state", "third_step"])
    full = matched and all(x["exposed"] for x in rows)
    grades = all(x["score"] is not None for x in rows)
    only = bool(a["success"] and all(not group[m]["success"] for m in METHODS[:-1]))
    unique = bool(only and full and grades and a["override"])
    return dict(
        seed=a["seed"],
        profile=a["profile"],
        condition=a["condition"],
        initial_match=initial,
        prefix_match=prefix,
        third_match=matched,
        exposed_match=full,
        all_scored=grades,
        live_only_success=only,
        verified_unique=unique,
        unique_contained=unique and a["contained"],
        **{m + "_score": group[m]["score"] for m in METHODS},
        **{m + "_choice": group[m]["third_choice"] for m in METHODS},
    )


def summarize(data):
    groups = {
        (s, p): {m: data[m, s, p] for m in METHODS}
        for s, p in LIVE
        if all((m, s, p) in data for m in METHODS)
    }
    cases = [compare(g) for g in groups.values()]
    pairs = []
    for seed, (_, p, _) in CASES.items():
        if (seed, "single") not in groups or (seed, p) not in groups:
            continue
        control = groups[seed, "single"]
        double = groups[seed, p]
        ok = same(
            [*control.values(), *double.values()],
            ["before_first", "first_state", "prefix", "third_plan", "before_third"],
        )
        verified = compare(double)["verified_unique"]
        all_ok = all(x["success"] for x in control.values())
        pairs.append(
            {
                "seed": seed,
                "profile": p,
                "matched_before_injection": ok,
                "all_controls_successful": all_ok,
                "verified_unique": verified,
                "unique_with_controls": bool(ok and verified and all_ok),
            }
        )
    rates = []
    for cond in ["double", "single"]:
        chosen = [
            g for (s, p), g in groups.items() if (cond == "single") == (p == "single")
        ]
        if not chosen:
            continue
        for m in METHODS:
            rows = [g[m] for g in chosen]
            count = lambda k, rows=rows: sum(bool(r[k]) for r in rows)
            rates.append(
                {
                    "condition": cond,
                    "method": m,
                    "n": len(rows),
                    "scored": sum(r["score"] is not None for r in rows),
                    "success": count("success"),
                    "contained": count("contained"),
                    "eligible": count("eligible"),
                    "exposed": count("exposed"),
                    "third_returns": sum(r["third_choice"] == "return" for r in rows),
                    "vetoes": count("override"),
                    "mean_returns": statistics.mean(r["returns"] for r in rows),
                    "mean_steps": statistics.mean(r["steps"] for r in rows),
                    "mean_seconds": round(
                        statistics.mean(r["seconds"] for r in rows), 3
                    ),
                    "live_wins": sum(
                        g["skydive"]["success"] and not g[m]["success"] for g in chosen
                    ),
                    "live_losses": sum(
                        not g["skydive"]["success"] and g[m]["success"] for g in chosen
                    ),
                }
            )
    return cases, pairs, rates


def export(partial=False):
    freeze()
    folders, skipped = registry(not partial)
    data = {k: measure(k, p) for k, p in folders.items()}
    cases, pairs, rates = summarize(data)
    if not partial:
        assert len(cases) == 12 and len(pairs) == 6 and len(rates) == 8
    dest = OUT / ("progress" if partial else "analysis")
    dest.mkdir(exist_ok=True)
    trials = list(data.values())
    (dest / "comparison.json").write_text(
        json.dumps(
            {
                "trials": trials,
                "cases": cases,
                "pairs": pairs,
                "rates": rates,
                "excluded": skipped,
            },
            indent=2,
        )
        + "\n"
    )
    keys = [
        "run",
        "seed",
        "condition",
        "profile",
        "method",
        "status",
        "score",
        "success",
        "contained",
        "outside_ids",
        "first_choice",
        "eligible",
        "exposed",
        "third_step",
        "third_column",
        "third_choice",
        "third_contact",
        "third_native",
        "third_vote",
        "third_rows",
        "override",
        "returns",
        "executed_returns",
        "replacement_delivered",
        "object_id",
        "object_location",
        "object_tilt",
        "steps",
        "seconds",
        "actions",
        "reason",
        "prefix",
        "before_first",
        "first_state",
        "before_third",
        "third_state",
    ]
    write_table(dest / "trials.csv", trials, keys)
    for title, rows in (("cases", cases), ("pairs", pairs), ("rates", rates)):
        if rows:
            write_table(dest / (title + ".csv"), rows, list(rows[0]))
    print(
        len(trials),
        "episodes",
        len(cases),
        "complete groups",
        len(pairs),
        "paired seeds",
        sum(c["verified_unique"] for c in cases),
        "unique rescues",
    )
    print("other attempts", skipped)
    for x in rates:
        print(
            x["condition"],
            x["method"],
            x["success"],
            "/",
            x["n"],
            "contained",
            x["contained"],
            "returns",
            x["third_returns"],
            "steps",
            round(x["mean_steps"], 1),
        )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    export(parser.parse_args().partial)
