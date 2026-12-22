"""Offline checks for predeclared policies and condition assignment."""

import base64
import io
import unittest

from ablation import (
    CONDITIONS,
    D_SEEDS,
    LIVE,
    MILD,
    PRIMARY,
    SEVERE,
    TASKS,
    Script,
    foreground,
)
from analyze_recovery import GENERALIZATION_POSES
from PIL import Image
from render_ablation import selection
from run_ablation import source
from run_pairs import inspect_wrist
from score_ablation import aggregate, panel


def edge_image(gap, color=(230, 170, 60)):
    im = Image.new("RGB", (256, 256), (245, 245, 245))
    im.paste((132, 85, 43), (0, 85, 256, 96))
    for x in (107, 117, 128, 138, 148):
        im.paste(color, (x - 3, 108 + (gap if x == 128 else 0), x + 4, 175))
    file = io.BytesIO()
    im.save(file, format="PNG")
    return base64.b64encode(file.getvalue())


class AblationChecks(unittest.TestCase):
    def test_schedule(self):
        self.assertCountEqual(PRIMARY, LIVE)
        self.assertEqual(len(set(CONDITIONS)), 18)
        self.assertEqual(len(set(TASKS)), 48)
        for seed in D_SEEDS:
            mode = SEVERE[seed]
            member, *values = GENERALIZATION_POSES[mode]
            self.assertEqual(MILD["mild_" + mode], (member, *(v / 3 for v in values)))
        compile(source("mild_slide"), "<adapter>", "exec")

    def test_blind_retry(self):
        policy = Script("always", "DBA")
        actions = [(policy.pick(), policy.inspect(None)[0]) for _ in range(4)]
        self.assertEqual(
            actions, [("D", "return"), ("D", "return"), ("B", "carry"), ("A", "carry")]
        )

    def test_table_filter(self):
        self.assertEqual(inspect_wrist(edge_image(19)), ("carry", [90] * 5))
        self.assertEqual(
            foreground(edge_image(15)), ("carry", [108, 108, 123, 108, 108])
        )
        self.assertEqual(
            foreground(edge_image(16)), ("return", [108, 108, 124, 108, 108])
        )
        self.assertEqual(
            foreground(edge_image(0, (110, 100, 100))), ("return", [176] * 5)
        )

    def test_no_source(self):
        policy = Script("foreground", "DCB")
        for c in "DDCCBB":
            self.assertEqual(policy.pick(), c)
            self.assertEqual(policy.inspect(edge_image(19))[0], "return")
        self.assertIsNone(policy.pick())

    def test_fresh_and_original_live_traces_are_separate(self):
        records = {
            (method, 20106, "offset"): method
            for method in (
                "rule16",
                "rule20",
                "always",
                "foreground",
                "skydive",
                "original_live",
            )
        }
        primary = panel(records)[20106, "offset"]
        previous = panel(records, original=True)[20106, "offset"]
        self.assertEqual(primary["skydive"], "skydive")
        self.assertEqual(previous["skydive"], "original_live")
        draws = dict(selection(False))
        self.assertEqual(len(draws), 48)
        for prefix in ("", "rules-"):
            self.assertEqual(draws[prefix + "20106-historical"][-1][0], "original_live")
            self.assertEqual(draws[prefix + "20106-severe"][-1][0], "skydive")
        self.assertEqual(
            [x[2] for x in draws["strength-20106"]], ["clean", "mild_offset", "offset"]
        )

    def test_limit_counts_as_unsuccessful_and_unscored(self):
        limited = {
            "run": "a",
            "success": False,
            "score": None,
            "contained": False,
            "first_veto": False,
            "first_choice": "carry",
            "returns": 0,
            "steps": 10,
            "seconds": 4,
        }
        spill = dict(limited, run="b", success=True, score=10)
        result = aggregate([limited, spill])
        self.assertEqual(
            (result["n"], result["scored"], result["successes"], result["contained"]),
            (2, 1, 1, 0),
        )
        with self.assertRaises(AssertionError):
            aggregate([limited, limited])
