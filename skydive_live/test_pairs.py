"""Unit tests for the visual baseline and the paired episode denominator."""

import base64
import io
import unittest

from PIL import Image
from run_pairs import inspect_wrist
from score_pairs import METHODS, aggregate, compare


def wrist(offset):
    image = Image.new("RGB", (256, 256))
    for i, x in enumerate((107, 117, 128, 138, 148)):
        top = 100 + (offset if i == 2 else 0)
        image.paste((225, 178, 10), (x - 3, top, x + 4, 175))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=100, subsampling=0)
    return base64.b64encode(out.getvalue())


def sample(method, success=False):
    return {
        "seed": 1,
        "method": method,
        "condition": "stress",
        "success": success,
        "contained_success": False,
        "steps": 100,
        "score": 10 if success else 9,
        "gate_seconds": 1,
        "seconds": 4,
        "returns": int(method != "direct"),
        "first_step": 20,
        "first_plan": "B",
        "first_ids": [1, 2, 3, 4, 5],
        "first_state": "abc",
        "fault_id": 3,
        "adapter": "def",
        "mujoco": "3",
        "first_wrist_crop": "xyz",
        "first_images": {"front": "a", "wrist": "b", "right": "c"},
        "veto": method != "direct",
        "actual_phase": "move_to_slot" if method == "direct" else "return_high",
    }


class PairTests(unittest.TestCase):
    def test_edge_threshold(self):
        self.assertEqual(inspect_wrist(wrist(15)), ("carry", [100, 100, 115, 100, 100]))
        self.assertEqual(inspect_wrist(wrist(16)), ("return", [100, 100, 116, 100, 100]))

    def test_credit_requires_actual_veto_and_matched_state(self):
        left = sample("direct")
        right = sample("skydive", True)
        self.assertTrue(compare(left, right)["rescued"])
        self.assertFalse(compare(left, {**right, "veto": False})["rescued"])
        self.assertFalse(compare(left, {**right, "first_state": "xyz"})["rescued"])
        self.assertFalse(compare({**left, "success": True}, right)["rescued"])
        right["first_images"]["right"] = "a"
        self.assertFalse(compare(left, right)["exact_images"])

    def test_exclude_clean_control_and_keep_spills_visible(self):
        runs = [sample(m, m != "direct") for m in METHODS]
        runs += [{**sample(m, True), "condition": "clean"} for m in METHODS]
        result = aggregate(runs, [])["stress"]
        self.assertEqual(result["direct"]["rate"], 0)
        self.assertEqual(result["skydive"]["rate"], 1)
        self.assertEqual(result["skydive"]["n"], 1)
        self.assertEqual(result["skydive"]["contained_successes"], 0)


if __name__ == "__main__":
    unittest.main()
