"""Offline checks for the live console boundary and independent alignment calculation."""

import math
import unittest
from unittest.mock import Mock

from analyze_recovery import measured_tilt
from server import Console
from transport import launch


class TiltTests(unittest.TestCase):
    def test_injection_and_audit_packets_stay_off_the_screen(self):
        app = Console()
        app.record = Mock()
        before = app.snapshot(-1)
        with app.lock:
            for kind in (
                "perturbation",
                "decision_audit",
                "tactile",
                "controller",
                "return_audit",
                "object_audit",
                "terminal_audit",
            ):
                app.apply_packet({"kind": kind, "step": 119, "object_id": 2, "angles_deg": [50]})
        self.assertEqual(app.snapshot(-1), before)
        self.assertEqual(app.record.call_count, 7)

    def test_deviation_is_relative_and_invariant_to_half_turn(self):
        for deg in (0, 30, 50, 180):
            angles = [10, 10, 10 + deg, 10, 10]
            axes = [[math.sin(math.radians(d)), 0, math.cos(math.radians(d))] for d in angles]
            expected = min(deg, 180 - deg)
            row = {
                "ids": list(range(5)),
                "axes": axes,
                "angles_deg": [0, 0, expected, 0, 0],
            }
            self.assertAlmostEqual(measured_tilt(row), expected)
            row["angles_deg"][2] += 1
            with self.assertRaises(AssertionError):
                measured_tilt(row)

    def test_bad_config_cannot_start_worker(self):
        for short, tilt in [(1, 2), (0, -1), (3, 0), (0, True)]:
            with self.assertRaises(ValueError):
                launch("test", "missing-columns", 20000, None, short, tilt)


if __name__ == "__main__":
    unittest.main()
