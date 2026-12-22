"""Frozen matched interventions and scripted decisions for the visual ablation."""

import base64
import io
import statistics
from pathlib import Path

from generalization import CASES
from PIL import Image
from run_pairs import inspect_wrist

ROOT = Path(__file__).resolve().parent
LOGS = ROOT.parent / "outputs" / "skydive-live"
PREVIOUS = LOGS / "generalization-final-20261217"
OUT = LOGS / "ablation-20261217"
D_SEEDS = (20101, 20106, 20104, 20114)
COLUMNS = {seed: columns for seed, columns, _ in CASES}
SEVERE = {seed: mode for seed, _, mode in CASES}
MILD = {
    "mild_reverse": (2, -40 / 3, 22 / 3, 2.0),
    "mild_offset": (1, 40 / 3, -16 / 3, -2.0),
    "mild_slide": (2, 0.0, -22 / 3, -5 / 3),
    "mild_reference": (2, 50 / 3, -6.0, 0.0),
}
PRIMARY = [(s, p) for s in D_SEEDS for p in ("clean", "mild_" + SEVERE[s], SEVERE[s])]
ORIGINAL = [(s, p) for s, _, p in CASES]
CONDITIONS = list(dict.fromkeys(PRIMARY + ORIGINAL))
LIVE = [
    (20106, "mild_offset"),
    (20114, "clean"),
    (20104, "slide"),
    (20101, "clean"),
    (20114, "mild_reference"),
    (20106, "offset"),
    (20104, "mild_slide"),
    (20101, "reverse"),
    (20106, "clean"),
    (20114, "reference"),
    (20104, "clean"),
    (20101, "mild_reverse"),
]
assert sorted(LIVE) == sorted(PRIMARY)
METHODS = ("rule16", "rule20", "always", "foreground", "skydive")
TASKS = (
    [(m, s, p) for s, p in CONDITIONS for m in ("always", "foreground")]
    + [("rule16", s, "clean") for s in D_SEEDS]
    + [(m, s, "mild_" + SEVERE[s]) for s in D_SEEDS for m in METHODS[:2]]
)
assert len(set(TASKS)) == len(TASKS) == 48


def level(profile):
    if profile == "clean":
        return "clean"
    return "mild" if profile in MILD else "severe"


def foreground(jpeg):
    """Reject tabletop-colored rows and isolated pixels before comparing leading edges."""
    with Image.open(io.BytesIO(base64.b64decode(jpeg))) as image:
        assert image.size == (256, 256) and image.mode == "RGB"

        def start(x):
            length = 0
            for y in range(90, 176):
                r, g, b = image.getpixel((x, y))
                length = length + 1 if r - b >= 90 and g - b >= 35 else 0
                if length >= 4:
                    return y - 3
            return 176

        edges = [
            statistics.median(start(x) for x in range(c - 2, c + 3))
            for c in (107, 117, 128, 138, 148)
        ]
        gap = max(abs(v - statistics.median(edges)) for v in edges)
        return ("return" if 176 in edges or gap >= 16 else "carry"), edges


class Script:
    """No access to condition, simulator state, seed or object identities."""

    def __init__(self, method, columns):
        assert method in METHODS[:-1]
        self.method, self.columns = method, columns
        self.selected = columns[0]
        self.returns = dict.fromkeys(columns, 0)
        self.carries = self.lifts = 0

    def pick(self):
        available = [x for x in self.columns if self.returns[x] < 2]
        if not available:
            return None
        if self.returns[self.selected] != 1:
            self.selected = available[-1] if self.carries else available[0]
        return self.selected

    def inspect(self, wrist):
        self.lifts += 1
        if self.method == "always":
            action, edges = ("return" if self.lifts <= 2 else "carry"), []
        elif self.method == "foreground":
            action, edges = foreground(wrist)
        else:
            action, edges = inspect_wrist(wrist, int(self.method[4:]))
        if action == "return":
            self.returns[self.selected] += 1
        else:
            self.returns[self.selected] = 0
            self.carries += 1
        return action, edges
