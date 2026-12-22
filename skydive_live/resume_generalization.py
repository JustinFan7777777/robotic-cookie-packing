"""Start a fresh console on the remaining fixed sequence after an interrupted desktop run."""

import argparse
import json
import sys

import server
from generalization import CASES


def resume(port):
    finished = []
    for path in sorted(server.LOGS.glob("*/trace.jsonl")):
        with path.open() as trace:
            first = trace.readline()
            if '"gen-live"' not in first:
                continue
            rows = [json.loads(line) for line in trace if line.endswith("\n")]
        if not rows or rows[-1]["kind"] != "closed":
            raise RuntimeError("The previous operator still has an open session.")
        if rows[-1]["status"] == "finished":
            finished.append(json.loads(first)["seed"])
    if finished != [seed for seed, _, _ in CASES[: len(finished)]]:
        raise RuntimeError("Finished seeds are not a unique prefix of the frozen schedule.")
    if len(finished) == len(CASES):
        raise SystemExit("Study already complete.")
    server.CASES = CASES[len(finished) :]
    print(
        "Resuming at", server.CASES[0][0], "with", len(server.CASES), "episodes left.", flush=True
    )
    sys.argv = [sys.argv[0], "--port", str(port), "--generalization"]
    server.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8884)
    resume(parser.parse_args().port)
