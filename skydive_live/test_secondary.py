"""Guard the paired schedule, secondary injection and unique-recovery definition."""

import unittest
from unittest.mock import patch

from score_secondary import compare
from secondary import CASES, FIRST, LIVE, METHODS, SECOND, OneLook, source


class SecondaryChecks(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(LIVE), 12)
        for s, (c, p, _) in CASES.items():
            self.assertEqual(len(set(c)), 3)
            self.assertCountEqual([v for seed, v in LIVE if seed == s], [p, "single"])
        self.assertEqual(len(SECOND), 6)
        self.assertEqual(FIRST, (1, 40, -16, -6))
        self.assertIn(b"prior_returns", source())

    def test_positive_first_vote_only(self):
        test = OneLook("DBA")
        with patch("secondary.foreground", return_value=("return", [90])) as fn:
            decisions = [(test.pick(), test.inspect(None)[0]) for _ in range(4)]
        fn.assert_called_once_with(None)
        self.assertEqual(
            decisions,
            [("D", "return"), ("D", "return"), ("B", "carry"), ("A", "carry")],
        )

    def test_negative_first_vote_only(self):
        test = OneLook("DBA")
        with patch("secondary.foreground", return_value=("carry", [90])) as fn:
            decisions = [(test.pick(), test.inspect(None)[0]) for _ in range(2)]
        fn.assert_called_once_with(None)
        self.assertEqual(decisions, [("D", "carry"), ("A", "carry")])

    def setUp(self):
        row = {
            "seed": 20214,
            "condition": "double",
            "profile": "lean",
            "eligible": True,
            "exposed": True,
            "adapter": "a",
            "mujoco": "v",
            "prefix": "x",
            "before_first": "f",
            "before_third": "t",
            "third_state": "z",
            "first_state": "b",
            "third_step": 492,
            "third_plan": ["B"],
            "third_ids": [1, 2, 3, 4, 5],
            "third_choice": "carry",
            "override": False,
            "contained": False,
            "success": False,
            "score": 9,
        }
        self.group = {m: row.copy() for m in METHODS}
        self.group["skydive"].update(
            override=True, third_choice="return", success=True, score=10
        )

    def test_containment_distinct(self):
        case = compare(self.group)
        self.assertTrue(case["verified_unique"])
        self.assertFalse(case["unique_contained"])

    def test_unmatched_does_not_count(self):
        for k in [
            "before_first",
            "prefix",
            "third_ids",
            "third_state",
            "third_plan",
            "before_third",
        ]:
            with (
                self.subTest(field=k),
                patch.dict(self.group["foreground"], {k: "other"}),
            ):
                self.assertFalse(compare(self.group)["verified_unique"])

    def test_stop_and_other_success_do_not_count(self):
        for m, key, value in [
            ("foreground", "success", True),
            ("once", "score", None),
            ("always", "exposed", False),
            ("skydive", "override", False),
        ]:
            with self.subTest(method=m), patch.dict(self.group[m], {key: value}):
                self.assertFalse(compare(self.group)["verified_unique"])
