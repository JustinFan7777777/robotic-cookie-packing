"""Check completed A3 demo traces against the decision images and observed plans."""

import argparse
import base64
import hashlib
import itertools
import json
from pathlib import Path


def verify(folder: Path, *, allow_stopped: bool = False) -> dict:
    rows = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    start, end = rows[0], rows[-1]
    assert start["kind"] == "start" and start["run"] == folder.name
    # A scripted client can exit after recording Stop, before the daemon writes Closed.
    budget_stop = (
        allow_stopped
        and end["kind"] == "stop"
        and start.get("protocol") in {"gen16-rule", "gen20-rule"}
        and rows[-2].get("ticket") == 15
        and rows[-2].get("gate") == "pick"
    )
    if end["kind"] != "closed" and not budget_stop:
        raise ValueError("Incomplete trace. Wait for the worker to close and flush the stream.")
    stopped = budget_stop or end["status"] == "stopped"
    assert budget_stop or end["status"] == "finished" or (allow_stopped and stopped)
    assert len([row for row in rows if row["kind"] == "result"]) == int(not stopped)
    if stopped:
        assert any(
            row["kind"] == "stop"
            or (row["kind"] == "cancelled" and row.get("reason") == "Decision timed out")
            for row in rows
        )
        result = dict.fromkeys(("score", "goal", "success"))
        result.update(steps=max(row.get("step", 0) for row in rows), elapsed=end["elapsed"])
    assert (folder / "errors.log").stat().st_size == 0
    assert all(a["elapsed"] <= b["elapsed"] for a, b in itertools.pairwise(rows))
    pending = click = selected = None
    answers, images = [], 0
    for row in rows:
        kind = row["kind"]
        if row.get("gate") or kind == "result":
            tag = "final" if kind == "result" else f"decision-{row['ticket']:02d}"
            expected = {"front", "wrist", "right"}
            if row.get("gate") == "pick":
                expected.add("source")
            assert row["images"].keys() == expected
            for camera, digest in row["images"].items():
                jpg = (folder / f"{tag}-{camera}.jpg").read_bytes()
                assert hashlib.sha256(base64.b64encode(jpg)).hexdigest() == digest
                images += 1
        if row.get("gate"):
            assert pending is click is selected is None
            assert row["ticket"] == len(answers) + 1
            pending = row
        elif kind == "click":
            assert pending and click is None
            assert row["choice"] in pending["choices"]
            assert row["step"] == pending["step"] and row["ticket"] == pending["ticket"]
            click = row
        elif kind == "accepted":
            assert pending and click
            assert all(row[k] == click[k] for k in ("step", "ticket", "choice"))
            answers.append(row["choice"])
            if pending["gate"] == "pick":
                selected = row["choice"]
            pending = click = None
        elif kind == "plan":
            assert selected == row["column"]
            assert row["pick"] and all("ABCD"[col] == selected for col, _ in row["pick"])
            assert len(row["pick"]) == len(row["place"])
            selected = None
        elif kind == "rejected":
            assert row["choice"] == selected
            selected = None
        elif kind == "result":
            assert pending is click is selected is None
            result = row
    return {
        "run": folder.name,
        "seed": start["seed"],
        "operator_label": start["operator"],
        "actions": answers,
        "images_checked": images,
        "steps": result["steps"],
        "score": result["score"],
        "goal": result["goal"],
        "success": result["success"],
        "seconds": result["elapsed"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Verification requires assertions. Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-stopped", action="store_true")
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    for directory in args.folders:
        print(json.dumps(verify(directory, allow_stopped=args.allow_stopped)))
