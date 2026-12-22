"""Predeclared first and replacement grasp disturbances and policies for A3."""

import hashlib
import json

from ablation import LOGS, ROOT, Script, foreground

OUT = LOGS / "secondary-20261217"
# Member (zero based, increasing Y), local Y angle in degrees, world X/Z displacement in mm.
FIRST = (1, 40, -16, -6)
CASES = {
    20214: ("DBA", "lean", (2, 55, 7, -4)),
    20208: ("CBA", "reverse", (2, -50, -7, -4)),
    20229: ("DCB", "slide", (2, 0, -22, -5)),
    20215: ("DBA", "shift", (1, 0, 10, -5)),
    20220: ("CBA", "edge", (3, 50, 2, 0)),
    20201: ("DCA", "offset", (1, 40, -16, -6)),
}
ORDER = [
    (20214, True),
    (20229, False),
    (20208, True),
    (20220, False),
    (20215, True),
    (20201, False),
    (20229, True),
    (20214, False),
    (20220, True),
    (20208, False),
    (20201, True),
    (20215, False),
]
LIVE = [(s, CASES[s][1] if double else "single") for s, double in ORDER]
METHODS = ("always", "foreground", "once", "skydive")
NAMES = {
    "always": "Fixed retries",
    "foreground": "Foreground RGB",
    "once": "One look",
    "skydive": "Skydive",
}
COLUMNS = {s: c for s, (c, _, _) in CASES.items()}
SECOND = {label: pose for _, label, pose in CASES.values()}
assert len(set(LIVE)) == 2 * len(CASES)
assert len(SECOND) == len(CASES)


class OneLook(Script):
    """Read the first image once. Never consult later images."""

    def __init__(self, columns):
        super().__init__("always", columns)
        self.initial = None

    def inspect(self, wrist):
        edges = []
        if self.initial is None:
            self.initial, edges = foreground(wrist)
        if self.initial == "return":
            action, _ = super().inspect(None)
            return action, edges
        self.lifts += 1
        self.returns[self.selected] = 0
        self.carries += 1
        return "carry", edges


def make_policy(method, columns):
    assert method in METHODS[:-1]
    return OneLook(columns) if method == "once" else Script(method, columns)


def source():
    """Instrument the existing release adapter without changing V1 or its page."""
    raw = (ROOT / "simulation.py").read_text()

    def replace(a, b):
        nonlocal raw
        assert raw.count(a) == 1, a
        raw = raw.replace(a, b)

    start = raw.index("def install_tilt(")
    end = raw.index("class LiftAudit:", start)
    hook = raw[start:end]
    body = hook[hook.index("            xyz =") :]
    body = body.replace("POSE_ERRORS[profile]", "pose_error").replace(
        "mode=profile,", "mode=label,"
    )
    raw = (
        raw[:start]
        + f"FIRST_ERROR = {FIRST!r}\nSECOND_ERROR = {SECOND!r}\n\n"
        + '''def install_tilt(env, audit, attempt, profile):
    """Inject once at the first check and optionally on the first replacement."""
    import mujoco
    assert attempt == 1
    step = env.step
    visited = set()

    def disturbed_step(*args, **kwargs):
        attempt = audit.attempt
        if attempt in (1,3) and attempt not in visited and audit.policy.phase == "check_lift":
            visited.add(attempt)
            past = audit.prior_returns
            valid = (attempt == 1 or
                     (len(past) == 2 and past[0] == past[1] != audit.policy.selection))
            apply = valid and (attempt == 1 or profile != "single")
            send("checkpoint", attempt=attempt, step=audit.step, eligible=valid,
                 applied=apply, column=audit.policy.selection, prior_returns=past,
                 state_sha256=hashlib.sha256(env.data.qpos.tobytes() + env.data.qvel.tobytes()).hexdigest())
            if not apply:
                return step(*args, **kwargs)
            label = "primary" if attempt == 1 else profile
            pose_error = FIRST_ERROR if attempt == 1 else SECOND_ERROR[profile]
'''
        + body
        + raw[end:]
    )
    replace(
        "self.disturbed_id = None",
        "self.disturbed_id = None\n        self.prior_returns = []",
    )
    marker = 'if self.previous == "clear_source" and current != self.previous:'
    replace(
        marker,
        marker + "\n            self.prior_returns.append(self.policy.selection)",
    )
    # Store the actual selected column before recovery can reset the selector.
    replace(
        "self.prior_returns.append(self.policy.selection)",
        "self.prior_returns.append(self.lift_column)",
    )
    replace(
        'if current == "check_lift":',
        'if current == "check_lift":\n            self.lift_column = self.policy.selection',
    )
    compile(raw, "<secondary adapter>", "exec")
    return raw.encode()


def freeze(check=True):
    paths = [
        "secondary.py",
        "run_secondary.py",
        "secondary-protocol.md",
        "ablation.py",
        "run_ablation.py",
        "simulation.py",
        "server.py",
        "index.html",
        "transport.py",
        "run_pairs.py",
        "generalization.py",
    ]
    lines = [
        hashlib.sha256((ROOT / file).read_bytes()).hexdigest()
        + "  skydive_live/"
        + file
        + "\n"
        for file in paths
    ]
    if check:
        assert (OUT / "frozen.sha256").read_text() == "".join(lines)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "frozen.sha256").open("x") as f:
            f.writelines(lines)
        (OUT / "adapter.py").write_bytes(source())
    assert (OUT / "adapter.py").read_bytes() == source()


def history():
    for log in sorted(LOGS.glob("*/trace.jsonl")):
        with log.open() as f:
            header = f.readline()
            if '"sec-' not in header:
                continue
            h = json.loads(header)
            if not h["protocol"].startswith("sec-"):
                continue
            rows = [json.loads(t) for t in f if t.endswith("\n")]
        status = "active"
        if rows and rows[-1]["kind"] == "closed":
            status = rows[-1]["status"]
            if any(e["kind"] == "limit" for e in rows):
                status = "limit"
        yield (h["protocol"][4:], h["seed"], h["profile"]), status, log.parent
