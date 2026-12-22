"""Recount the ten matched trials per method from the portable camera archive."""

import argparse
import csv
import json
from pathlib import Path

from generalization import CASES
from verify import verify

METHODS = {"gen16-rule": "rule16", "gen20-rule": "rule20", "gen-live": "skydive"}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def recount(root: Path):
    design = {s: p for s, _, p in CASES}
    outcomes = {}
    for row in read_csv(root / "trials.csv"):
        folder = root / "evidence" / row["run"]
        events = [
            json.loads(x) for x in (folder / "trace.jsonl").read_text().splitlines()
        ]
        start = events[0]
        seed, method = start["seed"], METHODS[start["protocol"]]
        assert start["profile"] == design[seed] == row["profile"]
        assert seed == int(row["seed"]) and method == row["method"]
        assert (seed, method) not in outcomes
        trace = verify(folder, allow_stopped=True)
        assert trace["actions"] == row["actions"].split()
        terminal = [e["metrics"] for e in events if e["kind"] == "terminal_audit"]
        scored = trace["score"] is not None
        if scored:
            (metrics,) = terminal
            assert trace["goal"] == 10 and trace["score"] == int(row["score"])
            assert trace["score"] == metrics["new_correct_cookies"]
            success = trace["success"]
            assert not success or trace["score"] == 10
            contained = (
                success
                and not metrics["outside_cookie_ids"]
                and metrics["cookies_in_source"] == metrics["expected_source_count"]
            )
        else:
            # Reject infrastructure timeouts. Only the original client budget stop qualifies.
            assert events[-1]["kind"] == "stop" and len(trace["actions"]) == 14
            assert not terminal and not row["score"] and method != "skydive"
            success = contained = False
        assert row["success"] == str(success) and row["contained_success"] == str(
            contained
        )
        outcomes[seed, method] = (success, contained, scored)

    methods = list(METHODS.values())
    assert set(outcomes) == {(s, m) for s in design for m in methods}
    stress = [s for s in design if design[s] != "clean"]
    cohorts = {
        "stress": stress,
        "clean": [s for s in design if s not in stress],
        "all": list(design),
        "stress_all_scored": [
            s for s in stress if all(outcomes[s, m][2] for m in methods)
        ],
    }
    for profile in sorted(set(design.values()) - {"clean"}):
        cohorts[profile] = [s for s in design if design[s] == profile]
    for column in ("C", "D"):
        cohorts[f"stress_start_{column}"] = [
            s for s, cols, _ in CASES if s in stress and cols.startswith(column)
        ]
    table = read_csv(root / "success-rates.csv")
    seen = set()
    for row in table:
        name, method = row["subset"], row["method"]
        seeds = cohorts[name]
        assert (name, method) not in seen and list(
            map(int, row["seeds"].split())
        ) == seeds
        seen.add((name, method))
        counts = [sum(outcomes[s, method][i] for s in seeds) for i in range(3)]
        assert counts == [int(row[k]) for k in ("successes", "contained", "scored")]
        assert len(seeds) == int(row["n"])
        assert float(row["rate"]) == counts[0] / len(seeds)
        assert float(row["contained_rate"]) == counts[1] / len(seeds)
        print(
            name,
            method,
            f"{counts[0]}/{len(seeds)}",
            f"no spills {counts[1]}/{len(seeds)}",
        )
    assert seen == {(k, m) for k, seeds in cohorts.items() if seeds for m in methods}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=Path("."))
    recount(parser.parse_args().archive)
