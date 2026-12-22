"""Independently verify the portable study with Python 3.10+ and the standard library."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path

from verify import verify

METHODS = ("rule16", "rule20", "always", "foreground", "skydive")
PRIMARY = {20101: "reverse", 20106: "offset", 20104: "slide", 20114: "reference"}
PREVIOUS = {
    **PRIMARY,
    20100: "clean",
    20123: "clean",
    20102: "slide",
    20151: "offset",
    20120: "reverse",
    20108: "reference",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class LocalPages(HTMLParser):
    def __init__(self, root):
        super().__init__()
        self.root = root
        self.movies = set()

    def handle_starttag(self, tag, attrs):
        for attr, value in attrs:
            if attr in ("src", "href", "poster", "data-movie") and not value.startswith(
                "#"
            ):
                target = self.root / value
                assert target.resolve().is_relative_to(self.root.resolve())
                assert target.is_file() and target.stat().st_size, value
                if target.suffix == ".mp4":
                    self.movies.add(value)


def episode(folder):
    r = verify(folder, allow_stopped=True)
    trace = [json.loads(x) for x in (folder / "trace.jsonl").read_text().splitlines()]
    head = trace[0]
    protocol = head["protocol"]
    method = {
        "gen16-rule": "rule16",
        "gen20-rule": "rule20",
        "gen-live": "skydive",
    }.get(protocol, protocol.removeprefix("abl-"))
    assert method in METHODS and (method == "skydive") == (
        head["operator"] == "Skydive"
    )
    p = head["profile"]
    acts = r["actions"]
    assert len(acts) <= 14
    lifts = [x for x in acts if x in ("return", "carry")]
    first = next(e for e in trace if e["kind"] == "decision_audit")
    contact = next(e for e in trace if e["kind"] == "tactile")
    native = next(e for e in trace if e["kind"] == "controller")
    transition = next(
        e for e in trace if e["kind"] == "phase" and e["step"] == native["step"]
    )
    back = [e["attempt"] for e in trace if e["kind"] == "return_audit"]
    veto = (
        lifts[0] == "return"
        and len(first["ids"]) == contact["count"] == 5
        and contact["status"] == "ok"
        and native["phase"] == "move_to_slot"
        and transition["phase"] == "return_high"
        and transition["error"] == "operator.return"
        and 1 in back
    )
    metrics = [e["metrics"] for e in trace if e["kind"] == "terminal_audit"]
    if r["score"] is None:
        assert not metrics and (
            len(acts) == 14 or any(e["kind"] == "limit" for e in trace)
        )
        contained = False
    else:
        (m,) = metrics
        assert r["score"] == m["new_correct_cookies"] and r["goal"] == 10
        contained = (
            bool(r["success"])
            and not m["outside_cookie_ids"]
            and m["cookies_in_source"] == m["expected_source_count"]
        )
    return dict(
        r,
        profile=p,
        method=method,
        new=protocol.startswith("abl-"),
        success=bool(r["success"]),
        first_state=first["state_sha256"],
        first_veto=veto,
        physical_returns=len(back),
        contained=contained,
        returns=lifts.count("return"),
        first_choice=lifts[0],
        level="clean"
        if p == "clean"
        else "mild"
        if p.startswith("mild_")
        else "severe",
    )


def tables(root):
    base = root / "analysis"
    data = json.loads((base / "comparison.json").read_text())
    raw = {}
    for row in data["runs"]:
        run = row["run"]
        assert run not in raw and Path(run).name == run
        record = raw[run] = episode(root / "evidence" / run)
        for key in (
            "seed",
            "profile",
            "method",
            "new",
            "score",
            "success",
            "contained",
            "level",
            "returns",
            "steps",
            "first_choice",
            "first_veto",
            "physical_returns",
            "actions",
            "first_state",
        ):
            assert row[key] == record[key], (run, key)
    assert len(raw) == 94 and sum(r["new"] for r in raw.values()) == 60
    indexed = {}
    for a in data["assignments"]:
        group, seed, profile, method = a["panel"], a["seed"], a["profile"], a["method"]
        key = group, seed, profile, method
        assert key not in indexed
        rec = indexed[key] = raw[a["run"]]
        assert (rec["seed"], rec["profile"], rec["method"]) == key[1:]
        if method == "skydive":
            assert rec["new"] == (group == "matched")
    expected = {
        ("matched", s, p, m)
        for s, v in PRIMARY.items()
        for p in ("clean", "mild_" + v, v)
        for m in METHODS
    }
    expected.update(("previous", s, p, m) for s, p in PREVIOUS.items() for m in METHODS)
    assert set(indexed) == expected
    assert Counter(Counter(x["run"] for x in indexed.values()).values()) == {
        1: 78,
        2: 16,
    }
    scored = defaultdict(list)
    for (group, s, p, m), rec in indexed.items():
        assert indexed[group, s, p, "skydive"]["first_state"] == rec["first_state"]
        for level in ("all", rec["level"]):
            scored[group, level, m].append(rec)
        if (
            group == "previous"
            and p != "clean"
            and all(indexed[group, s, p, i]["score"] is not None for i in METHODS)
        ):
            scored[group, "severe_all_scored", m].append(rec)
    assert len(scored) == len(data["summary"]) == 40
    for row in data["summary"]:
        items = scored.pop((row["panel"], row["level"], row["method"]))
        assert row["n"] == len(items) and row["successes"] == sum(
            x["success"] for x in items
        )
        assert row["scored"] == sum(x["score"] is not None for x in items)
        assert row["contained"] == sum(x["contained"] for x in items)
        assert row["vetoes"] == sum(x["first_veto"] for x in items)
        assert row["first_returns"] == sum(x["first_choice"] == "return" for x in items)
        for k in ("steps", "returns"):
            assert row["mean_" + k] == statistics.mean(x[k] for x in items)
    for f, label in [
        ("rates", "summary"),
        ("pairs", "pairs"),
        ("assignments", "assignments"),
        ("trials", "runs"),
        ("matching", "within_seed"),
    ]:
        with (base / (f + ".csv")).open(newline="") as csvfile:
            rows = list(csv.DictReader(csvfile))
        for a, b in zip(rows, data[label], strict=True):
            for k, v in a.items():
                value = b[k]
                assert v == (
                    ""
                    if value is None
                    else " ".join(map(str, value))
                    if isinstance(value, list)
                    else str(value)
                ), (k, v)
    assert len(data["pairs"]) == 88 and all(x["matched"] for x in data["pairs"])
    assert len(data["within_seed"]) == 4
    for row in data["within_seed"]:
        assert (
            row["runs"] == 16
            and row["mismatched_steps"] == 0
            and row["shared_camera_steps"] > 0
        )
        assert all(
            row[k] == 1
            for k in (
                "plans",
                "phase_histories",
                "first_objects",
                "pre_injection_poses",
            )
        )
    print(
        "Verified",
        len(raw),
        "traces,",
        sum(x["images_checked"] for x in raw.values()),
        "JPEGs, 110 panel assignments and 40 summary rows.",
    )


def check(root):
    manifest = (root / "SHA256SUMS").read_text().splitlines()
    for line in manifest:
        fingerprint, relative = line.split("  ", 1)
        path = root / relative
        assert path.resolve().is_relative_to(root.resolve())
        assert digest(path) == fingerprint, relative
    parser = LocalPages(root)
    parser.feed((root / "index.html").read_text())
    parser.close()
    assert len(parser.movies) == 143, len(parser.movies)
    print(
        "Verified",
        len(manifest),
        "file hashes and",
        len(parser.movies),
        "linked movies.",
    )
    tables(root)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    check(parser.parse_args().folder)
