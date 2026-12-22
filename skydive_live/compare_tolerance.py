"""Compare the exploratory instruction with the original, up to the first changed answer."""

import argparse
import json
from pathlib import Path

from compare_tilt import evidence, image_differences


def compare(original, followup):
    a, left = evidence(original)
    b, right = evidence(followup)
    assert a["operator_label"] == b["operator_label"] == "Skydive"
    assert a["tilt_pick"] == b["tilt_pick"] == 2 and a["adapter"] == b["adapter"]
    gates = []
    displayed = set()
    for x, y in zip((r for r in left if r.get("gate")), (r for r in right if r.get("gate"))):
        for key in ("ticket", "step", "gate", "column", "planned"):
            assert x.get(key) == y.get(key)
        i = x["ticket"] - 1
        detail = "wrist" if x["gate"] == "lift" else "source"
        displayed.update(f"decision-{i + 1:02d}-{view}.jpg" for view in ("front", detail))
        gate = {
            "ticket": i + 1,
            "step": x["step"],
            "original": a["actions"][i],
            "followup": b["actions"][i],
        }
        if x["gate"] == "lift":
            one, two = (
                next(at for at in run["attempts"] if at["ticket"] == i + 1) for run in (a, b)
            )
            for key in (
                "raised_ids",
                "max_tilt_deg",
                "v1_phase",
                "tactile_status",
                "tactile_count",
            ):
                assert one[key] == two[key]
                gate[key] = one[key]
        gates.append(gate)
        if gate["original"] != gate["followup"]:
            break
    diffs = image_differences(original, followup, len(gates))
    return {
        "original": a["run"],
        "followup": b["run"],
        "matched_decisions_through_first_difference": gates,
        "jpeg_differences": diffs,
        "all_displayed_main_views_equal": all(d["file"] not in displayed for d in diffs),
        "last_gate_all_files_equal": not any(
            d["file"].startswith(f"decision-{len(gates):02d}-") for d in diffs
        ),
        "original_score": a["score"],
        "exploratory_run": b,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not disable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("followup", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.original, args.followup), indent=2))
