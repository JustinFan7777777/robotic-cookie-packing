"""Scripted no-veto comparison. Runs a private Console without a browser or Skydive."""

import argparse
import time

from server import ACTIVE, Console


def run(attempt: int) -> str:
    app = Console()
    app.sequence = [attempt]
    app.tilt = True
    app.command(
        {
            "op": "start",
            "run": "",
            "operator": "UI test",
            "seed": 20000,
            "task": "missing-columns",
        }
    )
    rev = -1
    deadline = time.monotonic() + 300
    columns = iter("AC")
    try:
        while time.monotonic() < deadline:
            s = app.snapshot(rev)
            rev = s["rev"]
            if "status" not in s:
                continue
            if s["status"] == "finished":
                print(s["run"], "score", s["score"], "/", s["goal"], flush=True)
                return s["run"]
            if s["status"] not in ACTIVE:
                raise RuntimeError(s["message"])
            if s["status"] == "waiting":
                frame = s["frame"]
                action = next(columns) if frame["gate"] == "pick" else "carry"
                print(s["run"], frame["step"], action, flush=True)
                app.command(
                    {
                        "op": "choose",
                        "run": s["run"],
                        "ticket": frame["ticket"],
                        "choice": action,
                    }
                )
        raise TimeoutError("No result within five minutes")
    finally:
        app.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=int, choices=[0, 1, 2], nargs="+")
    for attempt in parser.parse_args().attempt:
        run(attempt)
