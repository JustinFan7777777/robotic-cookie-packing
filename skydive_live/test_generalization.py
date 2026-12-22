"""Offline tests for threshold boundaries and the paired comparison."""

import base64
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from generalization import CASES
from PIL import Image
from run_pairs import inspect_wrist
from score_generalization import METHODS, paired, stats, success_table
from test_pairs import sample, wrist


class RecoveryTests(unittest.TestCase):
    def test_common_denominators(self):
        rows = []
        for seed in [20100, 20101, 20120, 20102]:
            for method in METHODS:
                row = sample(method, True)
                row.update(
                    seed=seed,
                    first_choice="carry",
                    condition="clean" if seed == 20100 else "stress",
                )
                if method == "rule20" and seed == 20120:
                    row.update(score=None, success=False)
                rows.append(row)
        rows.append({**rows[-1], "seed": 20101, "condition": "diagnostic"})
        table = success_table(rows, [20100, 20101, 20120])
        results = {(r["subset"], r["method"]): r for r in table}
        for method in METHODS:
            self.assertEqual(results["stress", method]["seeds"], [20101, 20120])
            self.assertEqual(results["stress_all_scored", method]["seeds"], [20101])
            self.assertEqual(results["clean", method]["seeds"], [20100])
            self.assertEqual(results["stress_start_D", method]["seeds"], [20101])
            self.assertEqual(results["stress_start_C", method]["seeds"], [20120])
        self.assertEqual(results["all", "rule20"]["rate"], 2 / 3)
        self.assertEqual(results["stress", "rule20"]["rate"], 0.5)
        self.assertEqual(results["stress", "rule20"]["scored"], 1)
        self.assertIsNone(stats([rows[7]])["mean_score"])

    def test_pixel_cutoffs(self):
        for n in (15, 16, 19, 20, 21):
            for limit in (16, 20):
                action, edges = inspect_wrist(wrist(n), limit)
                self.assertEqual(edges, [100, 100, 100 + n, 100, 100])
                self.assertEqual(action, "return" if n >= limit else "carry")

    def test_table_can_trigger_first_row(self):
        image = Image.new("RGB", (256, 256), (154, 99, 66))
        image.paste((235, 180, 25), (102, 112, 154, 176))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=95)
        for limit in (16, 20):
            self.assertEqual(
                inspect_wrist(base64.b64encode(buf.getvalue()), limit),
                ("carry", [90] * 5),
            )

    def test_design(self):
        self.assertEqual(len({s for s, _, _ in CASES}), 10)
        self.assertFalse(
            {s for s, _, _ in CASES} & {20000, 20001, 20020, 20014, 20034, 20017}
        )
        for profile in ("clean", "reference", "slide", "offset", "reverse"):
            columns = [c[0] for s, c, p in CASES if p == profile]
            self.assertCountEqual(columns, ["D", "C"])

    def test_return_then_split(self):
        def case(name, success):
            row = sample(name, success)
            row.update(profile="slide", run=name, first_choice="return", attempts=[])
            for number in (1, 2):
                reject = number == 1 or name == "skydive"
                a = {
                    "attempt": number,
                    "ticket": number * 2,
                    "step": number * 100,
                    "column": "C",
                    "choice": "return" if reject else "carry",
                    "rgb_edges": [105, 105, 124, 105, 105],
                    "edge_delta_px": 19,
                    "approved_veto": reject,
                    "state_sha256": str(number),
                }
                if reject:
                    a["return"] = {"step": number * 100 + 50}
                row["attempts"].append(a)
            return row

        rule = case("rule20", False)
        live = case("skydive", True)
        with TemporaryDirectory() as root:
            d = Path(root)
            (d / "decision-04-wrist.jpg").write_bytes(base64.b64decode(wrist(19)))
            folders = {"rule20": d, "skydive": d}
            result = paired(rule, live, folders)
            self.assertTrue(result["rescued"] and result["veto_at_split"])
            self.assertEqual(result["split"]["attempt"], 2)
            self.assertEqual(
                result["split"]["image_deltas"]["crop"]["different_pixels"], 0
            )
            self.assertFalse(result["contained_rescue"])
            self.assertFalse(
                paired(rule, {**live, "first_state": "changed"}, folders)["rescued"]
            )
            self.assertFalse(paired(rule, {**live, "veto": False}, folders)["rescued"])
            self.assertTrue(
                paired({**rule, "success": True}, {**live, "success": False}, folders)[
                    "loss"
                ]
            )
            self.assertEqual(stats([rule, live])["rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
