"""用课程专家的阶段边界采集同步的三路 RGB、本体观测和 SceneState。"""

import argparse
import hashlib
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.contracts import (
    EEF_POSE,
    FORCE,
    FRONT_IMAGE,
    LEFT_WRIST_IMAGE,
    RIGHT_WRIST_IMAGE,
    STATE,
    VELOCITY,
    validate_observation,
)
from a3_dual_arm_sim.sim.randomization import choose_column, load_randomization_config
from a3_dual_arm_sim.tasks.cookie_2x10_settings import load_cookie_2x10_settings
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from a3_dual_arm_sim.workflows.course_protocol import (
    COURSE_PROTOCOL,
    COURSE_STANDARD_PROFILES,
    COURSE_STANDARD_TASKS,
    COURSE_TASKS,
)

from aiagentproject.state_machine.oracle import read_scene

IMAGE_KEYS = (FRONT_IMAGE, LEFT_WRIST_IMAGE, RIGHT_WRIST_IMAGE)
DATASET_LIMIT = 5_000_000_000
EPISODE_LIMIT = 50_000_000
PHASE_EVENTS = {"LIFT": "pre_lift", "VERIFY_RELEASE": "post_retract"}
FALLEN_TASKS = ("tilted", "2x10-tilted")
TILT_TASKS = (*FALLEN_TASKS, "whole-row-lean", "2x10-whole-row-lean")
PREFILL_TASKS = ("prefilled", "variable-prefill")


def course_cases():
    return tuple(
        (task, profile)
        for task in COURSE_TASKS
        for profile in (COURSE_STANDARD_PROFILES if task in COURSE_STANDARD_TASKS else ("basic",))
    )


def episode_plan(stage, seed_start, repeats):
    cases = course_cases()
    min_seed = (
        100_400
        if stage == "prefill"
        else 100_100
        if stage in ("tilt", "fallen", "inventory")
        else 100_000
    )
    if seed_start < min_seed or repeats < 1:
        raise ValueError(f"需要训练种子 ≥{min_seed}，且每个组合至少采一次")
    if stage == "smoke":
        cases = tuple(
            case for case in cases if case != ("2x10", "medium") and case != ("2x10", "advanced")
        )
        repeats = 1
    if stage in ("tilt", "fallen"):
        tasks = TILT_TASKS if stage == "tilt" else FALLEN_TASKS
        cases = tuple((task, "basic") for task in tasks)
    if stage == "prefill":
        cases = tuple((task, "basic") for task in PREFILL_TASKS)
    if stage == "inventory":
        cases = tuple(case for case in cases if case[0] not in TILT_TASKS)
    return [(task, profile, seed_start + i) for i, (task, profile) in enumerate(cases * repeats)]


def _arrays_to_lists(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _json(value):
    return json.dumps(value, default=_arrays_to_lists, allow_nan=False, ensure_ascii=False)


def write_sample(path, observation, scene, *, event, step, audit_cameras):
    validate_observation(observation)
    if event not in ("reset", *PHASE_EVENTS.values()) or (event == "reset") != (step == 0):
        raise ValueError("采样时机与步数不匹配")
    images = {key: observation[key] for key in IMAGE_KEYS}
    public = {key: value for key, value in observation.items() if key not in IMAGE_KEYS}
    record = {
        "version": 1,
        "event": event,
        "step": step,
        "observation": public,
        "scene": asdict(scene),
        "audit_cameras": audit_cameras,
    }
    np.savez_compressed(path, metadata=np.array(_json(record)), **images)


def read_sample(path):
    with np.load(path, allow_pickle=False) as archive:
        record = json.loads(archive["metadata"].item())
        if record["version"] != 1:
            raise ValueError(f"未知的采样格式版本：{path}")
        observation = {**record["observation"], **{key: archive[key] for key in IMAGE_KEYS}}
    for key in (STATE, VELOCITY, EEF_POSE, FORCE):
        observation[key] = np.asarray(observation[key], dtype=np.float32)
    validate_observation(observation)
    return record, observation


class ContinueThroughRetraction:
    """采集侧延长成功回合，直至专家完成撤回或触及原有安全/步数边界。"""

    def __init__(self, simulator):
        self.simulator = simulator

    def __getattr__(self, name):
        return getattr(self.simulator, name)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.simulator.step(action)
        if info["success"] and not info.get("safety_reason"):
            terminated = False
        return observation, reward, terminated, truncated, info


class SamplingExpert:
    """包裹原专家。拍摄与标签读取期间仿真时钟保持不变。"""

    def __init__(self, runner, directory, episode_limit=EPISODE_LIMIT):
        self.runner = runner
        self.directory = directory
        self.episode_limit = episode_limit
        self.frames = []
        self.bytes = 0
        self.step = 0
        self.previous_phase = None

    def bind_env(self, env):
        self.env = env.simulator
        self.runner.bind_env(self.env)

    def reset(self, context):
        self.runner.reset(context)

    @property
    def expert(self):
        return self.runner.expert

    @property
    def phase_name(self):
        return self.runner.phase_name

    @property
    def finished(self):
        return self.runner.finished

    def act(self, observation, task):
        phase = self.phase_name
        if self.step == 0:
            self.capture("reset")
        if phase != self.previous_phase and phase in PHASE_EVENTS:
            self.capture(PHASE_EVENTS[phase])
        self.previous_phase = phase
        self.step += 1
        return self.runner.act(observation, task)

    def capture(self, event):
        env = self.env
        env.render_cameras = True
        try:
            observation = env._observation()
            scene = read_scene(env)
            cameras = {
                name: (
                    env.data.cam_xpos[index].copy(),
                    env.data.cam_xmat[index].reshape(3, 3).T.copy(),
                    float(env.model.cam_fovy[index]),
                )
                for name, index in env._camera_ids.items()
            }
        finally:
            env.render_cameras = False
        path = self.directory / f"{len(self.frames):04d}.npz"
        write_sample(path, observation, scene, event=event, step=self.step, audit_cameras=cameras)
        self.bytes += path.stat().st_size
        if self.bytes > self.episode_limit - 100_000:
            raise ValueError("回合超过单回合数据预算")
        self.frames.append({"file": path.name, "event": event, "step": self.step})


def make_benchmark(task, profile, *, fallen=False, reset_only=False):
    settings, first_grasp = (
        load_cookie_2x10_settings() if task == "2x10" else (load_randomization_config(), None)
    )
    settings["profile"] = profile
    extra = (
        {"tilt_level": "fallen", "max_steps": 1}
        if fallen
        else {"max_steps": 1}
        if reset_only
        else {}
    )
    return make_cookie_benchmark(
        task,
        protocol=COURSE_PROTOCOL,
        profile=profile,
        first_grasp=first_grasp,
        **extra,
        source_column=settings["source_column"],
        randomization_settings=settings,
    )


def _collect_episode(job):
    stage_dir, (task, profile, seed), episode_limit = job
    fallen = stage_dir.name == "fallen"
    prefill_reset = stage_dir.name == "prefill"
    destination = stage_dir / f"{task}@{profile}-{seed}"
    if destination.exists():
        return json.loads((destination / "episode.json").read_text(encoding="utf-8"))
    work = Path(tempfile.mkdtemp(dir=stage_dir, prefix=".episode-"))
    try:
        benchmark = make_benchmark(
            task, profile, fallen=fallen, reset_only=fallen or prefill_reset
        )
        env = benchmark.create_env(render_cameras=False)
        try:
            column = choose_column(benchmark.source_column, seed)
            expert = {"2x5": "same_column", "2x10": "variable_grasp"}.get(task, "course_expert")
            sampler = SamplingExpert(
                benchmark._episode_policy(expert, column, seed), work, episode_limit
            )
            score = benchmark.run_episode(sampler, seed, env=ContinueThroughRetraction(env))
        finally:
            env.close()
        result = {
            "task": task,
            "profile": profile,
            "seed": seed,
            "frames": sampler.frames,
            "steps": score.steps,
            "success": score.success,
            "phase": sampler.phase_name,
            "failure_reason": score.failure_reason,
        }
        if fallen:
            result.update(tilt_level="fallen", reset_only=True)
        elif prefill_reset:
            result.update(reset_only=True)
        metadata = work / "episode.json"
        metadata.write_text(_json(result) + "\n", encoding="utf-8")
        if sampler.bytes + metadata.stat().st_size > episode_limit:
            raise ValueError("回合超过单回合数据预算")
        work.rename(destination)
        return result
    finally:
        if work.exists():
            shutil.rmtree(work)


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finalize(stage_dir):
    episodes = []
    plan = stage_dir / "plan.json"
    entries = [(plan, _sha256(plan))]
    for directory in sorted(p for p in stage_dir.iterdir() if p.is_dir()):
        if directory.name.startswith("."):
            raise ValueError(f"有未完成的回合目录：{directory}")
        metadata = directory / "episode.json"
        episode = json.loads(metadata.read_text(encoding="utf-8"))
        frames = episode["frames"]
        if not frames or (frames[0]["event"], frames[0]["step"]) != ("reset", 0):
            raise ValueError(f"回合没有沉降后的开局帧：{directory}")
        for previous, current in pairwise(frames):
            if current["step"] <= previous["step"] or current["event"] == "reset":
                raise ValueError(f"回合帧顺序不合法：{directory}")
        events = [frame["event"] for frame in frames]
        if episode.get("phase") == "DONE" and events[1:] != [
            event for _ in range(events.count("pre_lift")) for event in PHASE_EVENTS.values()
        ]:
            raise ValueError(f"完成回合的试抬和撤回帧未配对：{directory}")
        files = [metadata, *(directory / frame["file"] for frame in episode["frames"])]
        entries.extend((path, _sha256(path)) for path in files)
        episodes.append({"path": directory.name, **episode})
    expected = sorted(tuple(job) for job in json.loads(plan.read_text(encoding="utf-8")))
    actual = sorted((row["task"], row["profile"], row["seed"]) for row in episodes)
    if actual != expected:
        raise ValueError("落盘回合与采集计划不一致")
    manifest = stage_dir / "manifest.json"
    manifest.write_text(_json({"version": 1, "episodes": episodes}) + "\n", encoding="utf-8")
    entries.append((manifest, _sha256(manifest)))
    sums = stage_dir / "SHA256SUMS"
    sums.write_text(
        "".join(f"{sha}  {path.relative_to(stage_dir).as_posix()}\n" for path, sha in entries),
        encoding="utf-8",
        newline="\n",
    )
    size = sum(path.stat().st_size for path, _ in entries) + sums.stat().st_size
    return {
        "episodes": len(episodes),
        "frames": sum(len(e["frames"]) for e in episodes),
        "bytes": size,
        "sha256sums": _sha256(sums),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=("smoke", "main", "tilt", "fallen", "inventory", "prefill"), required=True
    )
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 至少为 1")
    plan = episode_plan(args.stage, args.seed_start, args.repeats)
    stage_dir = args.output / args.stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    plan_path = stage_dir / "plan.json"
    plan_text = _json(plan) + "\n"
    if plan_path.exists() and plan_path.read_text(encoding="utf-8") != plan_text:
        parser.error("该目录已有不同的采集计划")
    outside = sum(
        path.stat().st_size
        for path in args.output.rglob("*")
        if path.is_file() and stage_dir not in path.parents
    )
    episode_limit = min(EPISODE_LIMIT, (DATASET_LIMIT - outside - 1_000_000) // len(plan))
    if episode_limit < 1_000_000:
        parser.error("剩余数据预算不足以给每个回合分配 1 MB")
    for directory in stage_dir.iterdir():
        if (
            directory.is_dir()
            and sum(p.stat().st_size for p in directory.iterdir()) > episode_limit
        ):
            parser.error(f"已存在回合超过当前预算：{directory}")
    seeds = {seed for _, _, seed in plan}
    for previous in args.output.glob("*/plan.json"):
        if previous != plan_path:
            previous_seeds = {row[2] for row in json.loads(previous.read_text(encoding="utf-8"))}
            if not seeds.isdisjoint(previous_seeds):
                parser.error(f"种子与已有采集计划重叠：{previous}")
    plan_path.write_text(plan_text, encoding="utf-8")
    jobs = [(stage_dir, spec, episode_limit) for spec in plan]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(_collect_episode, job) for job in jobs]):
            result = future.result()
            print(_json({**result, "frames": len(result["frames"])}), flush=True)
    print(_json(finalize(stage_dir)), flush=True)


if __name__ == "__main__":
    main()
