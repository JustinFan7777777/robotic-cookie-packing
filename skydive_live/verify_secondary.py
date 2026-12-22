"""Replay the secondary-study outcome checks without Pillow, MuJoCo or a server."""

import argparse
import csv
import hashlib
import json
import statistics
from html.parser import HTMLParser
from pathlib import Path

from verify import verify

METHODS = ("always", "once", "foreground", "skydive")
SEEDS = {
    20214: "lean",
    20208: "reverse",
    20229: "slide",
    20215: "shift",
    20220: "edge",
    20201: "offset",
}


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inspect(folder):
    raw = verify(folder, allow_stopped=True)
    lines = [json.loads(s) for s in (folder / "trace.jsonl").read_text().splitlines()]
    h = lines[0]
    prefix = "sec-"
    assert h["protocol"].startswith(prefix)
    m = h["protocol"].removeprefix(prefix)
    assert m in METHODS and h["operator"] == (
        "Skydive" if m == "skydive" else "UI test"
    )
    assert len(raw["actions"]) <= 14

    def events(k):
        return [r for r in lines if r["kind"] == k]

    def at(k, n):
        return next((t for t in events(k) if t.get("attempt") == n), {})

    scored = raw["score"] is not None
    assert scored != bool(events("limit"))
    success = bool(raw["success"])
    if scored:
        (terminal,) = events("terminal_audit")
        metrics = terminal["metrics"]
        assert raw["score"] == metrics["new_correct_cookies"] and (
            not success or raw["score"] == 10
        )
        contained = (
            success
            and metrics["cookies_in_source"] == metrics["expected_source_count"]
            and not metrics["outside_cookie_ids"]
        )
    else:
        contained = False
    first, third = at("decision_audit", 1), at("decision_audit", 3)
    tactile = at("tactile", 3)
    ctrl = at("controller", 3)
    choice = ctrl.get("choice")
    executed = next((e for e in events("phase") if e["step"] == ctrl.get("step")), {})
    prior = at("checkpoint", 3)
    fault = at("perturbation", 3)
    eligible = bool(prior.get("eligible") and third)
    if fault:
        assert fault["mode"] == h["profile"] and fault["step"] == prior["step"]
        if third:
            assert fault["step"] + 3 == third["step"]
    if h["profile"] == "single":
        assert not fault
    if h["profile"] != "single":
        assert h["profile"] == SEEDS[h["seed"]]
    override = bool(
        choice == "return"
        and tactile["status"] == "ok"
        and tactile["count"] == 5
        and len(third["ids"]) == 5
        and ctrl["phase"] == "move_to_slot"
        and executed.get("phase") == "return_high"
        and executed.get("error") == "operator.return"
        and at("return_audit", 3)
    )
    return dict(
        raw,
        success=success,
        method=m,
        profile=h["profile"],
        contained=contained,
        eligible=eligible,
        exposed=bool(fault and third),
        third_choice=choice,
        override=override,
        third_ids=third.get("ids"),
        before_first=at("checkpoint", 1).get("state_sha256"),
        first_state=first.get("state_sha256"),
        before_third=prior.get("state_sha256"),
        third_state=third.get("state_sha256"),
        third_step=third.get("step"),
        returns=raw["actions"].count("return"),
    )


class LocalLinks(HTMLParser):
    def __init__(self, root):
        super().__init__()
        self.root = root
        self.movies = set()

    def handle_starttag(self, tag, attrs):
        for key, rel in attrs:
            if key not in ("href", "src", "poster") or rel.startswith("#"):
                continue
            p = self.root / rel
            assert (
                p.resolve().is_relative_to(self.root.resolve())
                and p.is_file()
                and p.stat().st_size
            ), rel
            if p.suffix == ".mp4":
                self.movies.add(rel)


def verify_focus(root, rows):
    """Independently check the eight traces and the UI evidence cited in the film."""
    assert json.loads((root / "focus.json").read_text())["seed"] == 20201
    history = set()
    for condition in ("single", "offset"):
        images = {}
        for method in METHODS:
            r = rows[20201, condition, method]
            folder = root / "evidence" / r["run"]
            log = [
                json.loads(s) for s in (folder / "trace.jsonl").read_text().splitlines()
            ]
            assert r["third_step"] == 495 and r["third_ids"] == [40, 41, 42, 43, 44]
            assert r["actions"][:5] == ["D", "return", "D", "return", "C"]
            history.add((r["before_first"], r["first_state"], r["before_third"]))
            images[method] = sha(folder / "decision-06-wrist.jpg")
            (end,) = (e for e in log if e["kind"] == "terminal_audit")
            metrics = end["metrics"]
            if condition == "single":
                assert (
                    r["success"] and r["third_choice"] == "carry" and not r["exposed"]
                )
                continue
            assert r["exposed"]
            (disturbance,) = (
                e for e in log if e["kind"] == "perturbation" and e["attempt"] == 3
            )
            assert disturbance["object_id"] == 41 and disturbance["step"] == 492
            if method != "skydive":
                assert (
                    r["third_choice"] == "carry"
                    and r["score"] == 9
                    and r["steps"] == 872
                )
                assert metrics["outside_cookie_ids"] == [41]
                continue
            assert r["contained"] and r["override"] and r["steps"] == 1173
            assert r["actions"][5:] == [
                "return",
                "C",
                "return",
                "A",
                "carry",
                "A",
                "carry",
            ]
            assert [
                e["step"]
                for e in log
                if e["kind"] == "return_audit" and e["attempt"] >= 3
            ] == [560, 728]
            assert [
                e["ids"]
                for e in log
                if e["kind"] == "decision_audit" and e["attempt"] == 4
            ] == [r["third_ids"]]
            assert set(r["third_ids"]) <= set(end["source_ids"])
            assert end["target_ids"] == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
            assert metrics["disturbed_source_cookie_ids"] == [41, 61]
        assert images["foreground"] == images["skydive"]
    assert len(history) == 1


def verify_pack(root, *, gallery=True):
    inventory = (root / "SHA256SUMS").read_text().splitlines()
    for entry in inventory:
        expected, rel = entry.split("  ", 1)
        p = root / rel
        assert p.resolve().is_relative_to(root.resolve()) and sha(p) == expected, rel
    base = root / "analysis"
    data = json.loads((base / "comparison.json").read_text())
    rows = {}
    images = 0
    assert len(data["trials"]) == 48
    for t in data["trials"]:
        assert Path(t["run"]).name == t["run"]
        r = inspect(root / "evidence" / t["run"])
        for k in (
            "seed",
            "method",
            "profile",
            "score",
            "success",
            "contained",
            "third_choice",
            "third_step",
            "eligible",
            "exposed",
            "override",
            "third_ids",
            "before_first",
            "first_state",
            "before_third",
            "third_state",
            "actions",
            "steps",
            "returns",
        ):
            assert r[k] == t[k], (r["run"], k, r[k], t[k])
        key = (r["seed"], r["profile"], r["method"])
        assert key not in rows
        rows[key] = r
        images += r["images_checked"]
    expected = {
        (s, p, m)
        for s, profile in SEEDS.items()
        for p in ("single", profile)
        for m in METHODS
    }
    assert set(rows) == expected
    assert len({r["run"] for r in rows.values()}) == len(expected)
    verify_focus(root, rows)
    assert (
        len(data["cases"]) == 12 and len(data["rates"]) == 8 and len(data["pairs"]) == 6
    )
    for c in data["cases"]:
        s, p = c["seed"], c["profile"]
        group = [rows[s, p, m] for m in METHODS]
        video = json.loads((root / "comparisons" / f"{s}-{p}.json").read_text())
        assert (
            video["ids"] == [r["run"] for r in group]
            and tuple(video["methods"]) == METHODS
        )
        for r in group:
            assert c[r["method"] + "_score"] == r["score"]
            assert c[r["method"] + "_choice"] == r["third_choice"]
        if c["third_match"]:
            for k in (
                "first_state",
                "before_first",
                "before_third",
                "third_step",
                "third_ids",
                "third_state",
            ):
                assert group[0][k] is not None and all(
                    r[k] == group[0][k] for r in group
                )
        sole = group[-1]["success"] and all(not r["success"] for r in group[:-1])
        good = (
            sole
            and group[-1]["override"]
            and c["third_match"]
            and all(r["exposed"] and r["score"] is not None for r in group)
        )
        assert c["live_only_success"] == sole and c["verified_unique"] == good
    for a in data["rates"]:
        g = [
            r
            for (s, p, m), r in rows.items()
            if m == a["method"] and (a["condition"] == "single") == (p == "single")
        ]
        assert a["n"] == len(g) == 6
        for k in ["success", "contained", "eligible", "exposed"]:
            assert a[k] == sum(r[k] for r in g)
        assert a["third_returns"] == sum(r["third_choice"] == "return" for r in g)
        assert a["vetoes"] == sum(r["override"] for r in g)
        assert a["mean_steps"] == statistics.mean(r["steps"] for r in g)
    for label in ["rates", "trials", "pairs", "cases"]:
        with (base / (label + ".csv")).open(newline="") as f:
            for csvrow, row in zip(csv.DictReader(f), data[label], strict=True):
                for k, v in csvrow.items():
                    expected = row[k]
                    assert v == (
                        ""
                        if expected is None
                        else " ".join(map(str, expected))
                        if isinstance(expected, list)
                        else str(expected)
                    ), k
    if not gallery:
        print(f"{len(rows)} traces, {images} JPEGs and all 12 comparisons verified.")
        return
    links = LocalLinks(root)
    links.feed((root / "index.html").read_text())
    links.close()
    assert len(links.movies) == len(list(root.rglob("*.mp4"))) == 61
    print(
        len(inventory),
        "hashes,",
        len(rows),
        "traces,",
        images,
        "JPEGs,",
        len(links.movies),
        "linked movies verified",
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", nargs="?", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--records-only", action="store_true",
                        help="Verify traces, images and comparisons without a local movie gallery")
    args = parser.parse_args()
    verify_pack(args.root, gallery=not args.records_only)
