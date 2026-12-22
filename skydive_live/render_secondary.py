"""Export all completed physical recordings and synchronized four-method comparisons."""

import argparse
import subprocess
import time

from score_secondary import registry
from secondary import LIVE, OUT, ROOT

DISPLAY = ("always", "once", "foreground", "skydive")


def render(runs, individual):
    if individual:
        for p in runs.values():
            if not (p / "edited-4x.mp4").exists():
                subprocess.run(
                    ["node", ROOT / "replay.cjs", p, "4", "--edited"], check=True
                )
    for s, profile in LIVE:
        key = f"{s}-{profile}"
        if not all((m, s, profile) in runs for m in DISPLAY):
            continue
        if (OUT / "comparisons" / (key + ".mp4")).exists():
            continue
        ids = [runs[m, s, profile].name for m in DISPLAY]
        subprocess.run(
            ["node", ROOT / "secondary_replay.cjs", OUT, key, *ids], check=True
        )
        print(key, *ids, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--groups-only", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    while True:
        runs, _ = registry(not args.watch)
        render(runs, not args.groups_only)
        if not args.watch or len(runs) == 4 * len(LIVE):
            break
        if time.monotonic() - start > 5400:
            raise SystemExit("Unfinished schedule")
        time.sleep(12)
