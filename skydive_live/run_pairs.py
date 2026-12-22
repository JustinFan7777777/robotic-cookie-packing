"""Record reproducible no-veto trials and isolated scripted recovery pilots."""

import argparse
import base64
import io
import statistics
import time

from generalization import THRESHOLDS
from PIL import Image
from server import ACTIVE, Console


def inspect_wrist(jpeg, threshold=16):
    """Use only visible RGB to compare the leading edges of five strips."""
    with Image.open(io.BytesIO(base64.b64decode(jpeg))) as image:
        assert image.size == (256, 256)

        def edge(x):
            for y in range(90, 176):
                r, g, b = image.getpixel((x, y))
                if r - b >= 70 and g > b:
                    return y
            return 176

        rows = [
            statistics.median(edge(i) for i in range(x - 2, x + 3))
            for x in (107, 117, 128, 138, 148)
        ]
        delta = max(abs(y - statistics.median(rows)) for y in rows)
        return ("return" if delta >= threshold else "carry"), rows


def run(seed, columns, intervention, mode, profile="slip"):
    """Use the specified column order and keep every native V1 check active."""
    app = Console()
    app.sequence = [intervention]
    app.seeds = [seed]
    app.tilt = True
    app.profile = profile
    app.protocol = mode
    app.command(
        {
            "op": "start",
            "run": "",
            "operator": "UI test",
            "seed": seed,
            "task": "missing-columns",
        }
    )
    rev = -1
    deadline = time.monotonic() + 520
    completed = 0
    inspections = 0
    rejected = {}
    selected = columns[0]
    try:
        while time.monotonic() < deadline:
            s = app.snapshot(rev)
            rev = s["rev"]
            if "status" not in s:
                continue
            if s["status"] == "finished":
                print(s["run"], seed, mode, s["score"], "/", s["goal"], flush=True)
                return s["run"]
            if s["status"] not in ACTIVE:
                raise RuntimeError(s["message"])
            if s["status"] == "waiting":
                frame = s["frame"]
                if frame["ticket"] > 14:
                    raise RuntimeError("Pick budget exceeded")
                if frame["gate"] == "pick":
                    if mode.endswith("rule"):
                        available = [c for c in columns if rejected.get(c, 0) < 2]
                        if not available:
                            raise RuntimeError("No remaining source")
                        if rejected.get(selected, 0) != 1:
                            selected = available[-1] if completed else available[0]
                        action = selected
                    else:
                        action = columns[completed % len(columns)]
                else:
                    inspections += 1
                    if mode.endswith("rule"):
                        action, edges = inspect_wrist(frame["wrist"], THRESHOLDS.get(mode, 16))
                        print(s["run"], "edges", edges, flush=True)
                        if action == "return":
                            rejected[selected] = rejected.get(selected, 0) + 1
                        else:
                            rejected[selected] = 0
                    else:
                        retry = mode == "pilot-retry" and inspections == intervention
                        action = "return" if retry else "carry"
                    completed += int(action == "carry")
                print(s["run"], seed, mode, frame["step"], action, flush=True)
                app.command(
                    {
                        "op": "choose",
                        "run": s["run"],
                        "ticket": frame["ticket"],
                        "choice": action,
                    }
                )
        raise TimeoutError("Episode exceeded the wait budget")
    finally:
        app.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "direct",
            "rule",
            "pilot-rule",
            "nominal-rule",
            "pilot-direct",
            "pilot-retry",
            "nominal",
        ],
    )
    parser.add_argument("cases", nargs="+", help="SEED:COLUMNS[:ATTEMPT], e.g. 20000:AC:1")
    args = parser.parse_args()
    for case in args.cases:
        seed, columns, *attempt = case.split(":")
        if not columns or set(columns) - set("ABCD") or len(attempt) > 1:
            parser.error("Invalid column or attempt sequence")
        which = int(attempt[0]) if attempt else 1
        if which not in (1, 2):
            parser.error("Choose which approach to perturb, 1 or 2")
        run(int(seed), columns, 0 if args.mode.startswith("nominal") else which, args.mode)
