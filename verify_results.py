"""Recount the archived experiment results without loading the policy or contacting a server."""

import csv
import hashlib
import io
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E = ROOT / "evidence"
C = E / "controller"
S = E / "search"
sys.dont_write_bytecode = True


def expect(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: {actual!r}, expected {expected!r}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def data(name):
    return (ROOT / name).read_bytes()


def integrity():
    for manifest in ("contents.sha256", "evidence.sha256"):
        for line in (ROOT / manifest).read_text().splitlines():
            sha, name = line.split("  ", 1)
            expect(name, digest(data(name)), sha)
    print("Evidence and controller checksums verified.")


def controller():
    report = json.loads(data("reference/seed-0.json"))
    expect(
        "schedule",
        (
            report["status"],
            report["is_standard_assessment"],
            report["assessment_plan"],
            report["seed_start"],
            len(report["tasks"]),
        ),
        ("complete", True, "course-140-v1", 0, 22),
    )
    outcomes = {}
    counts = {"base": [0, 0], "bonus": [0, 0]}
    for case, task in report["tasks"].items():
        eps = task["episodes"]
        expect(case, sorted(ep["seed"] for ep in eps), list(range(task["episodes_requested"])))
        group = counts["bonus" if task["group"] == "bonus" else "base"]
        for ep in eps:
            outcomes[case, ep["seed"]] = (ep["success"], ep["score"], ep["steps"])
            group[0] += int(ep["success"])
            group[1] += 1
            if not ep["success"]:
                expect("timeout", ep["steps"], task["max_steps"])
    expect("rehearsal", counts, {"base": [111, 120], "bonus": [20, 20]})
    expect("total", (len(outcomes), report["total"]["successes"]), (140, 131))
    expect("rehearsal raw score", sum(v[1] for v in outcomes.values()), 1845)
    expected = set(outcomes)
    paired = []
    for start, stages in [(20000, [138, 140, 140]), (21000, [135, 135, 140])]:
        rows = csv_rows(data(f"reference/pairs-{start}.csv"))
        keys = {(x["case"], int(x["seed"]) - start) for x in rows}
        expect("paired schedule", (len(rows), keys == expected), (140, True))
        expect(
            "stages", [sum(int(x[f]) for x in rows) for f in ("original", "first", "final")], stages
        )
        paired.extend(rows)
        for x in rows:
            outcomes[x["case"], int(x["seed"])] = (
                bool(int(x["final"])),
                int(x["final_score"]),
                int(x["final_steps"]),
            )
    expect(
        "development scores",
        [sum(int(r[k]) for r in paired[:140]) for k in ("original_score", "final_score")],
        [1939, 1953],
    )
    recovered = [x for x in paired if x["original"] == "0"]
    expect(
        "seven timeouts",
        (
            len(recovered),
            sum(int(x["original_steps"]) for x in recovered),
            sum(int(x["final_steps"]) for x in recovered),
        ),
        (7, 60000, 7518),
    )
    for name, n in [("package-test", 9), ("smoke", 1)]:
        rows = read(C / (name + ".json"))
        expect(name, (len(rows), len({(x["case"], x["seed"]) for x in rows})), (n, n))
        for x in rows:
            expect(name, (x["success"], x["score"], x["steps"]), outcomes[x["case"], x["seed"]])
    print("Frozen runs: 131/140 (111/120 base + 20/20 bonus), 140/140, 140/140.")
    print(
        "  Measured tuning stages: 273 -> 275 -> 280 of 280. Seven timeouts: 60000 -> 7518 steps."
    )
    print(
        "  Archived package checks: 9/9 matches. Repeat of the same smoke case: 10/10 in 425 steps."
    )
    return {(x["case"], int(x["seed"])): int(x["original"]) for x in paired[:140]}


def baselines(dev):
    learned = csv_rows((C / "paired-140.csv").read_bytes())
    expect(
        "baseline alignment",
        (len(learned), {(r["case"], int(r["seed"])) for r in learned} == set(dev)),
        (140, True),
    )
    for method, n, raw in zip(
        ["ACT", "SmolVLA", "π0.5 aligned", "π0.5 dual"], [31, 8, 24, 51], [139, 30, 110, 237]
    ):
        expect(method + " raw score", sum(int(r[method + " score"]) for r in learned), raw)
        expect(
            method,
            (
                sum(int(r[method + " score"]) > 0 for r in learned),
                sum(int(r[method + " strict"]) for r in learned),
            ),
            (n, 0),
        )
    for method, count in [("expert", 127), ("stage2b", 76), ("oracle", 140)]:
        rec = read(C / f"vs-{method}.json")
        groups = list(rec["tasks"].values())
        gains, losses, total = [
            sum(x[field] for x in groups) for field in ("wins", "losses", "paired")
        ]
        # Paired wins also use a cookie-count tiebreaker. Only strict success deltas apply here.
        delta = sum(x["left"]["success"] - x["right"]["success"] for x in rec["differences"])
        expect(method + " strict difference", delta, sum(x["success_delta"] for x in groups))
        expect(
            method + " raw score",
            1939 - sum(x["left"]["score"] - x["right"]["score"] for x in rec["differences"]),
            {"expert": 1853, "stage2b": 1847, "oracle": 1953}[method],
        )
        expect(
            method,
            (total, sum(dev.values()) - sum(x["success_delta"] for x in groups)),
            (140, count),
        )
        if method == "stage2b":
            diffs = rec["differences"]
            expect("memory", (gains, losses), (63, 1))
            expect(
                "paired outcomes",
                sum(x["left"]["success"] - x["right"]["success"] for x in diffs),
                62,
            )
            for x in diffs:
                expect("paired left", int(x["left"]["success"]), dev[x["case"], x["seed"]])
    metrics = read(C / "cnn.json")
    a, b = [set(metrics[k]) for k in ("train_seeds", "eval_seeds")]
    expect("CNN split", (len(a), len(b), len(a & b)), (242, 98, 0))
    m = metrics["estimated_crop"]["overall"]["all"]["target_occupancy"]
    expect("target slots", (sum(row[k] for k, row in m["confusion"].items()), m["n"]), (7093, 7100))
    print("Learned policies: 0 strict each. Expert: 127/140.")
    print("  Target slots: 7093/7100. Development: 76 -> 138 -> 140 of 140. Memory: +63, -1.")


def skydive():
    trials = csv_rows(data("skydive/analysis/trials.csv"))
    methods = ["always", "once", "foreground", "skydive"]
    seeds = {20201, 20208, 20214, 20215, 20220, 20229}
    keys = {(r["method"], r["condition"], int(r["seed"])) for r in trials}
    expect(
        "Skydive panel",
        (len(trials), keys == set(itertools.product(methods, ["single", "double"], seeds))),
        (48, True),
    )
    for method, winner in zip(methods, [set(), set(), {20215}, {20201}]):
        for condition in ("single", "double"):
            wins = {
                int(r["seed"])
                for r in trials
                if r["method"] == method and r["condition"] == condition and r["success"] == "True"
            }
            expect(method + " " + condition, wins, seeds if condition == "single" else winner)
    for r in trials:
        if r["seed"] == "20201" and r["condition"] == "double":
            expect(
                "video outcome",
                (r["third_choice"], int(r["score"]), int(r["steps"])),
                ("return", 10, 1173) if r["method"] == "skydive" else ("carry", 9, 872),
            )
        if r["seed"] == "20201" and r["method"] == "skydive":
            expect("detector", (r["third_step"], r["third_rows"]), ("495", "109 95 95 90 109"))
    expect(
        "matched exposures",
        sum(
            r["exposed"] == "True"
            for r in trials
            if r["method"] == "skydive" and r["condition"] == "double"
        ),
        5,
    )
    print(
        "Fixed, one look, RGB, Skydive: single 6/6 each. Double: 0, 0, 1, 1 of 6."
    )
    print("  RGB won on 20215, Skydive on 20201 (+301 control steps). Both detector vectors agree.")


def search():
    # Isolated Python omits the script directory from the import path.
    sys.path.insert(0, str(ROOT / "auto_research"))
    from compare_arms import summary

    results = summary(S)
    rounds = read(S / "search-summary.json")["rounds"]
    pressure = read(S / "pressure/paired.json")
    total = [0, 0, 0]
    for arm, expected, full in [
        ("agent", [2, 2, 2, 3, 3, 3], 37),
        ("random", [3, 2, 3, 3, 2, 2], 39),
        ("history", [2, 2, 1, 1, 1, 2], 41),
    ]:
        rows = [r for r in rounds if r["arm"] == arm]
        expect(arm, [sum(c["success"] for c in r["cases"]) for r in rows], expected)
        pairs = pressure[arm]["pairs"]
        expect("full", (len(pairs), sum(r["success"] for r in pairs)), (46, full))
        if arm != "history":
            configs = [r["parameters"] for r in rows]
            single = sum(
                sum(a[k] != b[k] for k in a) == 1 for a, b in itertools.combinations(configs, 2)
            )
            expect("one-field pairs", single, 5 if arm == "agent" else 2)
        selected = rows[pressure[arm]["candidate"]["round"] - 1]["cases"]
        table = {(r["condition"], r["case"]): r for r in pairs}
        expect("unique full cases", len(table), 46)
        for c in selected:
            r = table[c["condition"], c["case"]]
            expect("cutoff decision", c["success"], r["success"])
            total[0] += c["steps"]
            total[1] += r["steps"]
            total[2] += int(c["hold_stopped"])
    expect("early stopping", total, [50912, 145705, 13])
    agent = [r for r in rounds if r["arm"] == "agent"]
    folder = S / "agent-decisions"
    for i in range(2, 7):
        proposal = read(folder / f"round-{i:02d}-candidate.json")
        prior = (folder / f"round-{i - 1:02d}-results.json").read_bytes()
        expect("prior results", json.loads(prior) == agent[i - 2], True)
        expect("prior file", digest(prior), proposal["prior_sha256"])
        expect("parameters", proposal["parameters"], agent[i - 1]["parameters"])
        if not proposal["prediction"].strip():
            raise ValueError("Missing prediction")
    result = results["strict_pairs"]["agent_vs_history"]["fixed_46"]
    expect("matched comparison", (result["wins"], result["losses"]), (1, 5))
    print("Five linked proposals. One-field pairs: agent 5, random 2.")
    print("  Full comparison: agent 37/46, random 39/46, historical 41/46.")
    print("  Early stops: 13 of 21. All labels agree. Saved 94793 of 145705 steps (65.1%).")


if __name__ == "__main__":
    print("OFFLINE archive audit. This command does not simulate new episodes.")
    integrity()
    baselines(controller())
    skydive()
    search()
    import subprocess
    sys.stdout.flush()
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "skydive_live/verify_secondary.py"),
         str(ROOT / "skydive"), "--records-only"],
        check=True,
    )
    print("PASS")
