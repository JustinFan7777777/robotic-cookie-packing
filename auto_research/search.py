"""Screen S2 candidates and evaluate matched outcomes."""

import argparse
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha1, sha256
from pathlib import Path
from queue import Queue

from aiagentproject.state_machine import fields

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "experiment.json").read_text(encoding="utf-8"))
BASE_POLICY = "aiagentproject.state_machine.fields:make_policy_from_env"
CANDIDATE_POLICY = "search_policy:make_candidate"
SCREEN_POLICY = "search_policy:make_screen"
ARMS = ("agent", "random", "history")
PHASES = ("phase", "failure_reason", "score", "success", "steps", "wall_seconds")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if read_json(path) != value:
            raise ValueError(f"已有冻结记录与本次输入不一致：{path}")
        return
    pending = path.with_suffix(".json.pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


@dataclass(frozen=True)
class Case:
    condition: str
    case: str
    scene: str

    @property
    def spec(self):
        return (
            "source_xy=oracle"
            if self.condition == "oracle"
            else self.condition.replace("noise-", "noise:")
        )


PANEL = [
    Case(f"{field}=noise-4mm", name, "sentinel" if sentinel else "negative")
    for field, name, sentinel in CONFIG["panel"]
]


@dataclass(frozen=True)
class Candidate:
    arm: str
    round: int
    snapshot: int
    code_sha: str
    parameters: dict

    @property
    def policy(self):
        return CANDIDATE_POLICY if self.parameters else BASE_POLICY


def rankings(record):
    cases = record["cases"]
    return (
        sum(case["success"] for case in cases),
        sum(case["success"] for case in cases if case["scene"] == "sentinel"),
        -record["round"],
    )


def arm_winners(history):
    return {arm: max([rec for rec in history if rec["arm"] == arm], key=rankings) for arm in ARMS}


def make_grid():
    grid = CONFIG["grid"]
    values = [dict(zip(grid, item, strict=True)) for item in itertools.product(*grid.values())]
    baseline = values.pop(0)
    return baseline, values


def propose(history, baseline, grid, out, turn):
    """第一轮固定提案，后续等待 Agent 审阅上一轮的本臂结果。"""
    if not history:
        return {**baseline, "tight_neighbor_clearance_m": 0.003}, {
            "method": "first_trace_hypothesis",
            "reference": CONFIG["historic_evidence"],
            "prediction": CONFIG["effects"]["tight_neighbor_clearance_m"],
        }
    handoff = out / "agent-decisions"
    prior = handoff / f"round-{turn - 1:02d}-results.json"
    save_json(prior, history[-1])
    digest = sha256(prior.read_bytes()).hexdigest()
    instruction = handoff / f"round-{turn:02d}-candidate.json"
    print(f"等待 Agent 第 {turn} 轮决策 {instruction}；上一轮 {prior} SHA256 {digest}", flush=True)
    while not instruction.is_file():
        time.sleep(10)
    choice = read_json(instruction)
    values = choice["parameters"]
    if (
        choice["round"] != turn
        or choice["prior_sha256"] != digest
        or values not in grid
        or any(values == rec["parameters"] for rec in history)
        or not choice["evidence"].strip()
        or not choice["prediction"].strip()
    ):
        raise ValueError(f"Agent 提案违反原筛选预算、网格或证据关联：{instruction}")
    return values, {"method": "agent_review", **choice}


class Research:
    def __init__(self, out, devices, workers):
        self.repo = Path(os.environ["S2_REPO"])
        self.sim = self.repo / "third_party/a3_dual_arm_sim"
        self.history = Path(os.environ["HISTORY_ROOT"])
        self.reference = self.repo / "outputs/20261203-robust-pose/round6/refined/accept"
        self.out = out
        self.commits = read_json(self.history / "index.json")
        if len(self.commits) != CONFIG["rounds"] or self.commits[-1] != CONFIG["base_commit"]:
            raise ValueError("人工候选的冻结提交索引与配置不一致")
        self.devices = Queue()
        bindings = [tuple(pair.split(":")) for pair in devices]
        for physical, egl in itertools.islice(itertools.cycle(bindings), workers):
            self.devices.put((physical, egl))
        self.workers = workers
        self.verify_inputs()

    def verify_inputs(self):
        sim_sha = subprocess.check_output(["git", "-C", self.sim, "rev-parse", "HEAD"], text=True)
        lock = subprocess.check_output(
            ["git", "-C", self.repo, "show", f"{CONFIG['base_commit']}:uv.lock"]
        )
        if (
            sim_sha.strip() != CONFIG["sim_commit"]
            or sha256(lock).hexdigest() != CONFIG["lock_sha256"]
        ):
            raise ValueError("仿真器或 S2 锁文件校验失败")
        if read_json(self.reference / "candidate.json")["sha"] != CONFIG["base_commit"]:
            raise ValueError("官方历史基线不是冻结 S2")
        manifests = {}
        for index, commit in enumerate(self.commits, 1):
            actual = self.history / str(index) / "src"
            listing = subprocess.check_output(
                ["git", "-C", self.repo, "ls-tree", "-r", "--name-only", commit, "--", "src"],
                text=True,
            ).splitlines()
            if sorted(listing) != sorted(
                f"src/{file.relative_to(actual)}" for file in actual.rglob("*") if file.is_file()
            ):
                raise ValueError(f"历史第 {index} 轮源码文件列表不一致")
            blob_hashes = subprocess.check_output(
                ["git", "-C", self.repo, "ls-tree", "-r", commit, "--", "src"],
                text=True,
            ).splitlines()
            for entry in blob_hashes:
                metadata, name = entry.split("\t")
                data = (actual.parent / name).read_bytes()
                blob = sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False)
                if blob.hexdigest() != metadata.split()[-1]:
                    raise ValueError(f"历史第 {index} 轮源码与提交不一致：{name}")
            manifests[str(index)] = {"sha": commit, "files": len(listing)}
        save_json(self.out / "verified-source.json", manifests)

    def episode_row(self, path, case, expected=None):
        payload = read_json(path)
        run = payload["run"]
        (row,) = payload["episodes"]
        task, suffix = case.case.split("@", 1)
        profile, seed = suffix.rsplit("-", 1)
        if (
            run["task"] != task
            or (run["profile"] or "basic") != profile
            or row["seed"] != int(seed)
            or run["protocol"] != "course-v1"
            or run["seed_start"] != int(seed)
            or run["git_commit"] != CONFIG["sim_commit"]
            or run["protocol_sources_changed_during_run"]
            or run["git_diff"]
            or not 0 < row["steps"] <= run["max_steps"]
            or not math.isfinite(row["wall_seconds"])
        ):
            raise ValueError(f"评测身份、协议或步数不一致：{path}")
        if expected is not None:
            control_row, control_run = expected
            keys = ("max_steps", "success_conditions", "scenario_protocol", "config")
            if any(run[key] != control_run[key] for key in keys):
                raise ValueError(f"官方协议不一致：{path}")
            if fields._episode_identity(row) != fields._episode_identity(control_row):
                raise ValueError(f"回合初态不一致：{path}")
        return row, run

    def official_reference(self, case):
        return self.episode_row(self.reference / case.condition / case.case / "result.json", case)

    def episode(self, candidate, case, directory, *, screening, compare=True):
        expected = self.official_reference(case) if compare else None
        dirname = directory / case.condition / case.case
        dirname.mkdir(parents=True, exist_ok=True)
        result = dirname / "result.json"
        meta = {"candidate": asdict(candidate), "case": asdict(case), "screening": screening}
        save_json(dirname / "manifest.json", meta)
        if not result.is_file():
            pending = dirname / "result.pending.json"
            pending.unlink(missing_ok=True)
            if (
                not screening
                and candidate.code_sha == CONFIG["base_commit"]
                and not candidate.parameters
            ):
                source = self.reference / case.condition / case.case / "result.json"
                pending.write_bytes(source.read_bytes())
            else:
                physical, egl = self.devices.get()
                try:
                    src = self.history / str(candidate.snapshot) / "src"
                    env = {
                        **os.environ,
                        "PYTHONPATH": f"{HERE}:{src}:{self.sim / 'src'}",
                        "CUDA_VISIBLE_DEVICES": physical,
                        "MUJOCO_EGL_DEVICE_ID": egl,
                        "AIAGENT_FIELDS_SPEC": case.spec,
                        "S2_CANDIDATE": json.dumps(candidate.parameters),
                        "S2_SCREEN_POLICY": candidate.policy,
                        "S2_SCREEN_HOLD_STEPS": str(CONFIG["hold_steps"]),
                    }
                    task, suffix = case.case.split("@", 1)
                    profile, seed = suffix.rsplit("-", 1)
                    command = [
                        sys.executable,
                        "-u",
                        "-m",
                        "a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli",
                        "--protocol",
                        "course-v1",
                        "--policy",
                        SCREEN_POLICY if screening else candidate.policy,
                        "--task",
                        task,
                        "--profile",
                        profile,
                        "--episodes",
                        "1",
                        "--seed-start",
                        seed,
                        "--workers",
                        "1",
                        "--output",
                        str(pending),
                    ]
                    with (dirname / "run.log").open("a", encoding="utf-8") as log:
                        print(f"gpu={physical} egl={egl} {command}", file=log, flush=True)
                        subprocess.run(
                            command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT
                        )
                finally:
                    self.devices.put((physical, egl))
            self.episode_row(pending, case, expected)
            pending.replace(result)
        row, run = self.episode_row(result, case, expected)
        correct_policy = SCREEN_POLICY if screening else candidate.policy
        if run["policy"] != correct_policy:
            raise ValueError(f"评测工厂不一致：{result}")
        hold_stopped = (
            screening
            and row["phase"].partition(":")[0] == "hold"
            and (
                row["steps"] < run["max_steps"]
                and not row["success"]
                and row["failure_reason"] != "environment_safety_terminated"
            )
        )
        record = {
            **asdict(case),
            **{name: row[name] for name in PHASES},
            "hold_stopped": hold_stopped,
            "max_steps": run["max_steps"],
            "result": str(result.relative_to(self.out)),
        }
        print(
            f"{directory.name}/{case.condition}/{case.case} "
            f"{'成功' if row['success'] else row['phase']} {row['score']} 块 {row['steps']} 步 "
            f"{row['wall_seconds']} s",
            flush=True,
        )
        return record

    def run_cases(self, plan, *, screening):
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [
                pool.submit(self.episode, candidate, case, directory, screening=screening)
                for candidate, case, directory in plan
            ]
            return [future.result() for future in futures]

    def preflight(self):
        device_count = self.devices.qsize()
        bindings = [self.devices.get() for _ in range(device_count)]
        for device in bindings:
            self.devices.put(device)
        for physical, egl in sorted(set(bindings)):
            code = """
import mujoco
import torch
from OpenGL import GL
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
context = mujoco.GLContext(32, 32)
context.make_current()
vendor = GL.glGetString(GL.GL_VENDOR).decode()
assert "NVIDIA" in vendor
print(torch.cuda.get_device_name(0), vendor, GL.glGetString(GL.GL_RENDERER).decode())
context.free()
"""
            subprocess.run(
                [sys.executable, "-c", code],
                check=True,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": physical,
                    "MUJOCO_EGL_DEVICE_ID": egl,
                },
            )
        for case in PANEL:
            expected, _ = self.official_reference(case)
            if expected["success"] != (case.scene == "sentinel"):
                raise ValueError(f"历史七场标签与官方成绩不一致：{case}")
        candidate = Candidate("baseline", 0, 6, CONFIG["base_commit"], {})
        directory = self.out / "preflight"
        smoke = self.run_cases(
            [(candidate, case, directory) for case in (PANEL[2], PANEL[6])], screening=True
        )
        if not smoke[0]["hold_stopped"] or smoke[0]["success"] or not smoke[1]["success"]:
            raise ValueError("冒烟未通过：终止 hold 应提前截停，成功场应继续正式计分")
        official, _ = self.official_reference(PANEL[6])
        if any(smoke[1][key] != official[key] for key in ("phase", "score", "success", "steps")):
            raise ValueError("成功哨兵在筛选与官方历史版本中结果不一致")
        save_json(directory / "summary.json", smoke)

    def search(self):
        read_json(self.out / "preflight/summary.json")
        baseline, grid = make_grid()
        random_values = random.Random(CONFIG["random_seed"]).sample(grid, CONFIG["rounds"])
        save_json(self.out / "random-draws.json", random_values)
        history = []
        for turn, parameters in enumerate(random_values, 1):
            agent = [rec for rec in history if rec["arm"] == "agent"]
            agent_values, trail = propose(agent, baseline, grid, self.out, turn)
            candidates = [
                Candidate("agent", turn, 6, CONFIG["base_commit"], agent_values),
                Candidate("random", turn, 6, CONFIG["base_commit"], parameters),
                Candidate("history", turn, turn, self.commits[turn - 1], {}),
            ]
            directory = self.out / "screen" / f"round-{turn:02d}"
            save_json(
                directory / "proposals.json",
                {
                    "candidates": [asdict(candidate) for candidate in candidates],
                    "agent_reason": trail,
                },
            )
            rows = self.run_cases(
                [
                    (candidate, case, directory / candidate.arm)
                    for case in PANEL
                    for candidate in candidates
                ],
                screening=True,
            )
            summaries = [
                {**asdict(candidate), "cases": rows[index :: len(ARMS)]}
                for index, candidate in enumerate(candidates)
            ]
            save_json(directory / "summary.json", summaries)
            history.extend(summaries)
        winners = arm_winners(history)
        save_json(self.out / "search-summary.json", {"winners": winners, "rounds": history})

    def plans(self):
        oracle = self.reference / "oracle"
        a = {
            f"{task}@{profile}-{20000 + offset}"
            for task, profile, _, _, count, _ in fields.SCREEN_A_SPECS
            for offset in range(count)
        }
        d = {
            f"2x10@{profile}-{seed}"
            for profile in ("basic", "medium", "advanced")
            for seed in range(20000, 20003)
        }
        all_oracle = {path.parent.name for path in oracle.glob("*/result.json")}
        bc = {case for case in all_oracle if case.split("@", 1)[0] in fields.BATCH_BC_TASKS}
        if (len(a), len(bc), len(d), len(all_oracle)) != (14, 25, 9, 140):
            raise ValueError("正式计划和 S2 历史覆盖不一致")

        def noisy(level, include_bc):
            return [
                Case(f"{field}=noise-{level}mm", case, label)
                for field in ("source_xy", "target_xy")
                for label, group in (
                    ("A-screen", a),
                    ("B/C", bc if include_bc else ()),
                    ("D-spot", d),
                )
                for case in sorted(group)
            ]

        return (
            noisy(4, False),
            noisy(2, True),
            [Case("oracle", case, "full") for case in sorted(all_oracle)],
        )

    def paired(self, stage, selected, plan):
        candidates = [
            Candidate(**{key: value for key, value in row.items() if key != "cases"})
            for row in selected
        ]
        if not candidates:
            return {}
        directory = self.out / stage
        save_json(directory / "plan.json", [asdict(case) for case in plan])
        # 先派发已知耗时长的回合，避免末尾被单个回合拖住。
        ordered = sorted(
            plan,
            key=lambda case: (
                self.official_reference(case)[0]["success"],
                not case.case.startswith("2x10@"),
            ),
        )
        rows = self.run_cases(
            [
                (candidate, case, directory / candidate.arm)
                for case in ordered
                for candidate in candidates
            ],
            screening=False,
        )
        result = {}
        for index, candidate in enumerate(candidates):
            rows_by_case = {
                (row["condition"], row["case"]): row for row in rows[index :: len(candidates)]
            }
            pairs = []
            for case in plan:
                base, _ = self.official_reference(case)
                row = rows_by_case[(case.condition, case.case)]
                pairs.append(
                    {
                        **row,
                        "baseline": {key: base[key] for key in PHASES},
                        "baseline_result": str(
                            self.reference / case.condition / case.case / "result.json"
                        ),
                    }
                )
            wins = sum(r["success"] and not r["baseline"]["success"] for r in pairs)
            losses = sum(r["baseline"]["success"] and not r["success"] for r in pairs)
            discordant = wins + losses
            p_value = min(
                1.0,
                2
                * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
                / (2**discordant),
            )
            result[candidate.arm] = {
                "candidate": asdict(candidate),
                "n": len(pairs),
                "wins": wins,
                "losses": losses,
                "ties": len(pairs) - wins - losses,
                "mcnemar_exact_p": p_value,
                "successes": sum(row["success"] for row in pairs),
                "baseline_successes": sum(row["baseline"]["success"] for row in pairs),
                "pairs": pairs,
            }
        save_json(directory / "paired.json", result)
        return result

    def pressure(self):
        winners = read_json(self.out / "search-summary.json")["winners"]
        plan, _, _ = self.plans()
        paired = self.paired("pressure", list(winners.values()), plan)
        if any(row["baseline_successes"] != 41 or row["n"] != 46 for row in paired.values()):
            raise ValueError("正式 4 mm 基线回合数与历史报告不一致")
        save_json(
            self.out / "pressure" / "targets.json",
            {arm: row["successes"] >= CONFIG["target_successes"] for arm, row in paired.items()},
        )

    def gates(self):
        winners = read_json(self.out / "search-summary.json")["winners"]
        target_status = read_json(self.out / "pressure/targets.json")
        selected = [winners[arm] for arm, passed in target_status.items() if passed]
        _, noisy_plan, oracle_plan = self.plans()
        noisy = self.paired("gate-2mm", selected, noisy_plan)
        oracle = self.paired("gate-oracle", selected, oracle_plan)
        summary = {}
        for arm in ARMS:
            if arm not in oracle:
                summary[arm] = {"status": "4mm_target_not_reached"}
                continue
            if noisy[arm]["n"] != 96 or noisy[arm]["baseline_successes"] != 94:
                raise ValueError("正式 2 mm 基线回合数与历史报告不一致")
            if oracle[arm]["n"] != 140 or oracle[arm]["baseline_successes"] != 140:
                raise ValueError("正式无噪声基线回合数与历史报告不一致")
            summary[arm] = {
                "2mm_successes": noisy[arm]["successes"],
                "2mm_pass": noisy[arm]["successes"] >= 94,
                "oracle_successes": oracle[arm]["successes"],
                "oracle_pass": oracle[arm]["losses"] == 0,
            }
        save_json(self.out / "gates.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "search", "pressure", "gates"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    devices = args.devices.split()
    if not devices or args.workers < 1:
        parser.error("GPU 和 worker 数必须大于零")
    research = Research(args.out.resolve(), devices, args.workers)
    getattr(research, args.stage)()


if __name__ == "__main__":
    main()
