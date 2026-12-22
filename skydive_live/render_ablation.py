"""Render only real, completed groups and reuse individual camera clips when available."""

import argparse
import subprocess
import time

from ablation import CONDITIONS, D_SEEDS, OUT, ROOT, SEVERE, level
from score_ablation import registry


def groups(rules=False):
    for seed, profile in CONDITIONS:
        methods = ["rule16", "rule20"] if rules else ["always", "foreground"]
        prefix = "rules-" if rules else ""
        yield (
            f"{prefix}{seed}-{level(profile)}",
            [(m, seed, profile) for m in [*methods, "skydive"]],
        )
        if seed in D_SEEDS and profile == SEVERE[seed]:
            yield (
                f"{prefix}{seed}-historical",
                [(m, seed, profile) for m in [*methods, "original_live"]],
            )
    if rules:
        return
    for seed in D_SEEDS:
        yield (
            f"strength-{seed}",
            [
                ("skydive", seed, p)
                for p in ("clean", "mild_" + SEVERE[seed], SEVERE[seed])
            ],
        )


def render(items, individual=True, rules_only=False):
    if individual:
        for folder in items.values():
            if not (folder / "edited-4x.mp4").exists():
                subprocess.run(
                    ["node", ROOT / "replay.cjs", folder, "4", "--edited"], check=True
                )
    rendered = 0
    for label, keys in selection(rules_only):
        if not all(k in items for k in keys):
            continue
        rendered += 1
        if (OUT / "comparisons" / f"{label}.mp4").exists():
            continue
        ids = [items[k].name for k in keys]
        subprocess.run(
            ["node", ROOT / "ablation_replay.cjs", OUT, label, *ids], check=True
        )
        print(label, *ids, flush=True)
    return rendered


def selection(rules_only):
    if not rules_only:
        yield from groups()
    yield from groups(True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--groups-only", action="store_true")
    parser.add_argument("--rules-only", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    while True:
        runs, _ = registry(complete=not args.watch)
        finished = render(runs, not args.groups_only, args.rules_only)
        if not args.watch or (
            len(runs) == 94 and finished == len(list(selection(args.rules_only)))
        ):
            break
        if time.monotonic() - start > 5400:
            raise SystemExit("Still waiting for the remaining groups.")
        time.sleep(12)
    print(len(runs), "episodes", finished, "comparisons")
