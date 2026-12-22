"""Replay a selected rule without the injected fault. Never add these trials to the main table."""

import argparse

from generalization import CASES
from run_pairs import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "seeds", type=int, nargs="+", choices=[s for s, _, p in CASES if p != "clean"]
    )
    parser.add_argument("--threshold", choices=(16, 20), type=int, default=20)
    args = parser.parse_args()
    for seed, columns, _ in CASES:
        if seed in args.seeds:
            run(seed, columns, 0, f"gen{args.threshold}-rule", "clean")
