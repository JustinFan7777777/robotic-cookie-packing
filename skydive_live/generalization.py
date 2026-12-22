"""Frozen test cases. Columns are in right-to-left order."""

CASES = (
    (20101, "DCB", "reverse"),
    (20102, "CBA", "slide"),
    (20100, "DCA", "clean"),
    (20108, "CBA", "reference"),
    (20106, "DBA", "offset"),
    (20120, "CBA", "reverse"),
    (20104, "DCB", "slide"),
    (20123, "CBA", "clean"),
    (20114, "DCA", "reference"),
    (20151, "CBA", "offset"),
)

THRESHOLDS = {"gen16-rule": 16, "gen20-rule": 20}
PROFILES = {name for _, _, name in CASES}

if __name__ == "__main__":
    import argparse

    from run_pairs import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=THRESHOLDS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=[s for s, _, _ in CASES])
    args = parser.parse_args()
    for seed, columns, profile in CASES:
        if not args.seeds or seed in args.seeds:
            run(seed, columns, int(profile != "clean"), args.mode, profile)
