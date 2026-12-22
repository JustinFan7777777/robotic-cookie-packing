"""核对官方评测的完整性，按场景、档位与种子匹配冻结记录。"""

import csv
import json
import sys
from pathlib import Path

from aiagentproject.course_eval import make_plan, read_report, verify_report

POLICY = "rim_pick:make_policy"
REFERENCE = Path("reference")


def outcomes(report):
    return {
        (case, ep["seed"]): (ep["success"], ep["score"], ep["steps"])
        for case, spec in report["tasks"].items()
        for ep in spec["episodes"]
    }


def reference(start):
    plan = make_plan("full", POLICY, start)
    if start == 0:
        report = read_report(REFERENCE / "seed-0.json")
        verify_report(plan, report)
        return outcomes(report)
    if start not in (20000, 21000):
        return {}
    with (REFERENCE / f"pairs-{start}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {
        (case, seed)
        for case, spec in plan["tasks"].items()
        for seed in range(start, start + spec["episodes_requested"])
    }
    result = {
        (row["case"], int(row["seed"])): (
            bool(int(row["final"])),
            int(row["final_score"]),
            int(row["final_steps"]),
        )
        for row in rows
    }
    if len(rows) != 140 or result.keys() != expected:
        raise ValueError(f"Invalid reference panel: {start}")
    return result


def check(path):
    import a3_dual_arm_sim
    import mujoco
    import rim_pick
    import torch
    from OpenGL import GL

    import aiagentproject

    root = Path.cwd()
    for module in (a3_dual_arm_sim, aiagentproject, rim_pick):
        print(module.__name__, Path(module.__file__).resolve().relative_to(root))
    policy = rim_pick.make_policy()
    if policy.visual_provider.checkpoint.resolve() != root / "course-final.pt":
        raise ValueError("Unexpected checkpoint")
    print(
        "MuJoCo", mujoco.__version__, "Torch", torch.__version__, "CUDA", torch.cuda.is_available()
    )
    ctx = mujoco.GLContext(64, 64)
    try:
        ctx.make_current()
        print("EGL", GL.glGetString(GL.GL_RENDERER).decode())
        if b"NVIDIA" not in GL.glGetString(GL.GL_VENDOR):
            raise RuntimeError("Expected NVIDIA EGL")
    finally:
        ctx.free()

    plan = json.loads(path.read_bytes())
    if not (
        plan["is_standard_assessment"]
        and plan["assessment_plan"] == "course-140-v1"
        and plan["policy"] == POLICY
        and plan["seed_start"] == 0
        and len(plan["tasks"]) == 22
        and plan["base"]["expected"] == 120
        and plan["bonus"]["expected"] == 20
    ):
        raise ValueError("Unexpected course plan")
    print("Plan OK: 22 cases, 120 base + 20 bonus")
    for start in (0, 20000, 21000):
        rows = reference(start)
        print(f"Reference only, seed start {start}: {sum(v[0] for v in rows.values())}/{len(rows)}")


def compare(actual, expected):
    differences = 0
    common = actual.keys() & expected.keys()
    for key in sorted(common):
        if actual[key] != expected[key]:
            print(f"Difference {key}: actual {actual[key]}, reference {expected[key]}")
            differences += 1
    if common:
        print(f"Exact matches (success, score, steps): {len(common) - differences}/{len(common)}")
    else:
        print("No historical reference for these seeds.")
    if differences:
        raise SystemExit(1)


def one(path, task, profile, seed):
    report = read_report(path)
    [ep] = report["episodes"]
    seed = int(seed)
    if ep["seed"] != seed or report["summary"]["policy_name"] != POLICY:
        raise ValueError("Unexpected episode")
    case = f"{task}@{profile}" if task in ("2x5", "2x10") else task
    print(
        f"{case} seed {seed}: success={ep['success']} score={ep['score']}/{ep['max_score']} "
        f"steps={ep['steps']}"
    )
    actual = {(case, seed): (ep["success"], ep["score"], ep["steps"])}
    expected = {}
    for start in (0, 20000, 21000):
        if start <= seed < start + 10:
            expected = reference(start)
    compare(actual, expected)


def full(path, start):
    start = int(start)
    report = read_report(path)
    verify_report(make_plan("full", POLICY, start), report)
    if report["status"] != "complete" or not report["is_standard_assessment"]:
        raise ValueError("Incomplete or non-standard course assessment")
    actual = outcomes(report)
    if len(actual) != 140 or report["total"]["successes"] != sum(v[0] for v in actual.values()):
        raise ValueError("Inconsistent total")
    compare(actual, reference(start))


if __name__ == "__main__":
    command, filename, *args = sys.argv[1:]
    {"check": check, "one": one, "full": full}[command](Path(filename), *args)
