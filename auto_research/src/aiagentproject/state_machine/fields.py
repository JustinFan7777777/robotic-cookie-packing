"""逐字段配置 SceneState 来源（oracle、噪声、视觉），并支持跨夜扫描与配对评测。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from a3_dual_arm_sim.contracts import EEF_POSE, FRONT_IMAGE, LEFT_WRIST_IMAGE

from aiagentproject import course_eval
from aiagentproject.vision.estimators import (
    RimMatch,
    _locate_from_views,
    estimate_inventory,
    public_views,
    templates,
)

from .checks import CheckParams
from .oracle import read_scene
from .policy import StateMachinePolicy
from .scene_state import (
    Observation,
    ObserveRequest,
    Pose,
    Presence,
    ScanScope,
    SceneState,
    SceneUpdate,
    SourceBox,
    SourceSlot,
    TargetBox,
    TargetSlot,
    TiltClass,
    classify_tilt,
)
from .skills import SkillParams

if TYPE_CHECKING:
    from a3_dual_arm_sim.config import SimConfig
    from a3_dual_arm_sim.tasks.cookie_transfer import A3CookieTransferEnv

ENV_FIELDS_SPEC = "AIAGENT_FIELDS_SPEC"

FIELD_NAMES = (
    "source_xy",
    "source_yaw",
    "target_xy",
    "target_yaw",
    "source_presence",
    "source_tilt",
    "target_occupancy",
)
XY_FIELDS = frozenset({"source_xy", "target_xy"})
YAW_FIELDS = frozenset({"source_yaw", "target_yaw"})
RATE_FIELDS = frozenset({"source_presence", "source_tilt", "target_occupancy"})

BATCH_A_TASKS = (
    "2x5",
    "missing-columns",
    "partial-gaps",
    "cross-column",
    "tilted",
    "whole-row-lean",
)
BATCH_BC_TASKS = (
    "sparse-exact-ten",
    "prefilled",
    "variable-prefill",
    "two-boxes",
    "rotated-target",
)
DEV80_SPECS = (
    ("2x5", "basic", "2x5@basic", "standard", 10, 6000),
    ("2x5", "medium", "2x5@medium", "standard", 10, 6000),
    ("2x5", "advanced", "2x5@advanced", "standard", 10, 6000),
    ("missing-columns", "basic", "missing-columns", "expanded", 5, 6000),
    ("partial-gaps", "basic", "partial-gaps", "expanded", 5, 6000),
    ("cross-column", "basic", "cross-column", "expanded", 5, 6000),
    ("tilted", "basic", "tilted", "expanded", 5, 6000),
    ("whole-row-lean", "basic", "whole-row-lean", "expanded", 5, 6000),
    ("sparse-exact-ten", "basic", "sparse-exact-ten", "expanded", 5, 6000),
    ("prefilled", "basic", "prefilled", "bonus", 5, 6000),
    ("variable-prefill", "basic", "variable-prefill", "bonus", 5, 6000),
    ("two-boxes", "basic", "two-boxes", "bonus", 5, 6000),
    ("rotated-target", "basic", "rotated-target", "bonus", 5, 6000),
)
SCREEN_A_SPECS = (
    ("2x5", "basic", "2x5@basic", "standard", 2, 6000),
    ("2x5", "medium", "2x5@medium", "standard", 1, 6000),
    ("2x5", "advanced", "2x5@advanced", "standard", 1, 6000),
    ("missing-columns", "basic", "missing-columns", "expanded", 2, 6000),
    ("partial-gaps", "basic", "partial-gaps", "expanded", 2, 6000),
    ("cross-column", "basic", "cross-column", "expanded", 2, 6000),
    ("tilted", "basic", "tilted", "expanded", 2, 6000),
    ("whole-row-lean", "basic", "whole-row-lean", "expanded", 2, 6000),
)
BASIC60_SPECS = tuple(spec for spec in DEV80_SPECS if spec[1] == "basic")
ROTATED5_SPECS = (
    ("rotated-target", "basic", "rotated-target", "bonus", 5, 6000),
)
COHORTS = {
    "screen_a": SCREEN_A_SPECS,
    "dev80": DEV80_SPECS,
    "basic60": BASIC60_SPECS,
    "rotated5": ROTATED5_SPECS,
}

SIM_PROCESS_PATTERNS = (
    "a3_dual_arm_sim.examples.course_benchmark",
    "a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli",
    "aiagentproject.course_eval",
    "aiagentproject.vision.collect",
    "recover.py",
)

PST = timezone(timedelta(hours=-8))
CST = timezone(timedelta(hours=8))


class SourceKind(StrEnum):
    ORACLE = "oracle"
    NOISE = "noise"
    VISION = "vision"


@dataclass(frozen=True)
class FieldSource:
    kind: SourceKind = SourceKind.ORACLE
    level: float = 0.0

    def format_spec(self, field: str) -> str:
        if self.kind != SourceKind.NOISE:
            return self.kind.value
        if field in XY_FIELDS:
            return f"noise:{self.level * 1000:g}mm"
        if field in YAW_FIELDS:
            return f"noise:{np.rad2deg(self.level):g}deg"
        return f"noise:{self.level * 100:g}%"


def _parse_numeric_level(field: str, raw: str) -> float:
    text = raw.strip().lower()
    if not text:
        raise ValueError(f"{field} 噪声水平不能为空")
    if field in XY_FIELDS:
        if text.endswith("mm"):
            value = float(text[:-2]) / 1000.0
        elif text.endswith("m"):
            value = float(text[:-1])
        else:
            value = float(text)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{field} 位置噪声必须为非负有限值：{raw!r}")
        return value
    if field in YAW_FIELDS:
        if text.endswith("deg"):
            value = float(np.deg2rad(float(text[:-3])))
        elif text.endswith("rad"):
            value = float(text[:-3])
        else:
            value = float(np.deg2rad(float(text)))
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{field} 偏航噪声必须为非负有限值：{raw!r}")
        return value
    if text.endswith("%"):
        value = float(text[:-1]) / 100.0
    else:
        value = float(text)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{field} 概率必须位于 [0, 1]：{raw!r}")
    return value


def parse_field_source(field: str, value: FieldSource | str) -> FieldSource:
    """解析单个字段来源，内部统一转为米、弧度和 [0, 1] 概率。"""
    if field not in FIELD_NAMES:
        raise ValueError(f"未知 SceneState 字段：{field!r}")
    if isinstance(value, FieldSource):
        if value.kind == SourceKind.NOISE:
            if not np.isfinite(value.level) or value.level < 0:
                raise ValueError(f"{field} 噪声水平无效：{value.level}")
            if field in RATE_FIELDS and value.level > 1.0:
                raise ValueError(f"{field} 概率必须在 [0, 1]：{value.level}")
        return value
    text = str(value).strip()
    lower = text.lower()
    if lower in ("oracle", "vision"):
        return FieldSource(SourceKind(lower), 0.0)
    if lower.startswith("noise:"):
        return FieldSource(SourceKind.NOISE, _parse_numeric_level(field, text.split(":", 1)[1]))
    raise ValueError(f"{field} 来源格式无效：{value!r}，应为 oracle、vision 或 noise:<值>")


@dataclass(frozen=True)
class FieldsConfig:
    source_xy: FieldSource = FieldSource()
    source_yaw: FieldSource = FieldSource()
    target_xy: FieldSource = FieldSource()
    target_yaw: FieldSource = FieldSource()
    source_presence: FieldSource = FieldSource()
    source_tilt: FieldSource = FieldSource()
    target_occupancy: FieldSource = FieldSource()
    noise_seed: int = 0
    wrist_calibration: Literal["nominal", "calibrate"] = "nominal"

    def __post_init__(self) -> None:
        if self.wrist_calibration not in ("nominal", "calibrate"):
            raise ValueError(f"未知腕相机标定模式：{self.wrist_calibration!r}")
        for name in FIELD_NAMES:
            parsed = parse_field_source(name, getattr(self, name))
            object.__setattr__(self, name, parsed)

    def field_map(self) -> dict[str, FieldSource]:
        return {name: getattr(self, name) for name in FIELD_NAMES}

    def is_pure_oracle(self) -> bool:
        return all(
            src.kind == SourceKind.ORACLE or (src.kind == SourceKind.NOISE and src.level == 0.0)
            for src in self.field_map().values()
        )

    def uses_vision(self) -> bool:
        return any(src.kind == SourceKind.VISION for src in self.field_map().values())

    def to_spec(self) -> str:
        parts = [
            f"{name}={src.format_spec(name)}"
            for name, src in self.field_map().items()
            if src.kind != SourceKind.ORACLE
        ]
        if self.noise_seed != 0:
            parts.append(f"noise_seed={self.noise_seed}")
        if self.wrist_calibration != "nominal":
            parts.append(f"wrist_calibration={self.wrist_calibration}")
        return ",".join(parts) if parts else "oracle"


def parse_fields_spec(spec: str | dict[str, Any]) -> FieldsConfig:
    """将配置串或字典解析为 FieldsConfig。"""
    if isinstance(spec, dict):
        data = dict(spec)
    else:
        text = spec.strip()
        if not text or text.lower() == "oracle":
            return FieldsConfig()
        if text.startswith("{"):
            data = json.loads(text)
        else:
            data = {}
            for item in text.split(","):
                item = item.strip()
                if not item or item.lower() == "oracle":
                    continue
                if "=" not in item:
                    raise ValueError(f"配置项缺少 '='：{item!r}")
                key, val = (part.strip() for part in item.split("=", 1))
                data[key] = val

    kwargs: dict[str, Any] = {}
    for key, val in data.items():
        if key in FIELD_NAMES:
            kwargs[key] = parse_field_source(key, val)
        elif key == "noise_seed":
            kwargs[key] = int(val)
        elif key == "wrist_calibration":
            kwargs[key] = str(val)
        else:
            raise ValueError(f"未知字段配置键：{key!r}")
    return FieldsConfig(**kwargs)


def _rot_z(angle_rad: float) -> np.ndarray:
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _box_pose_with_xy_yaw(
    pose: Pose, new_xy: np.ndarray | None, new_yaw: float | None
) -> Pose:
    pos = pose.position_m.copy()
    rot = pose.rotation.copy()
    if new_xy is not None:
        pos[:2] = np.asarray(new_xy, dtype=np.float64)
    if new_yaw is not None:
        rot = _rot_z(float(new_yaw) - pose.yaw_rad) @ rot
    return Pose(pos, rot)


def _estimate_vision_poses(
    observation: Observation,
    sim_config: SimConfig,
    calibration: np.ndarray,
    *,
    need_source_pose: bool,
    need_target_pose: bool,
) -> dict[int, RimMatch]:
    """仅读取公开观测与任务静态配置估计盒位姿，禁止接触仿真环境。"""
    front = observation.get(FRONT_IMAGE)
    if front is None or np.ptp(front) == 0:
        raise ValueError("视觉估计需要开启相机渲染（正面图为空或全常数）")
    views = public_views(observation, calibration)
    box_templates = templates(sim_config)
    matches: dict[int, RimMatch] = {}
    if need_source_pose:
        matches[0] = _locate_from_views(views, box_templates[0])
    if need_target_pose:
        for index in range(1, len(box_templates)):
            matches[index] = _locate_from_views(views, box_templates[index])
    return matches


def _estimate_vision_slots(
    observation: Observation,
    sim_config: SimConfig,
    calibration: np.ndarray,
    active_poses: tuple[Pose, ...],
) -> tuple[dict[Any, Any], list[dict[Any, Any]]]:
    """仅读取公开观测与当前生效盒位姿估计各槽位占用及倾斜。"""
    front = observation.get(FRONT_IMAGE)
    if front is None or np.ptp(front) == 0:
        raise ValueError("视觉估计需要开启相机渲染（正面图为空或全常数）")
    views = public_views(observation, calibration)
    matches = tuple(
        RimMatch(np.asarray(pose.position_m[:2], dtype=np.float64), pose.yaw_rad, 1.0)
        for pose in active_poses
    )
    return estimate_inventory(views, sim_config.cookie_transfer, matches)


def _rigid_cookie_pose(old_box: Pose, new_box: Pose, cookie_pose: Pose) -> Pose:
    rel_rot = new_box.rotation @ old_box.rotation.T
    new_pos = new_box.position_m + rel_rot @ (cookie_pose.position_m - old_box.position_m)
    new_rot = rel_rot @ cookie_pose.rotation
    return Pose(new_pos, new_rot)


def _nominal_source_cookie_pose(
    src_pose: Pose, slot: SourceSlot, scene: SceneState
) -> Pose:
    xy = src_pose.position_m[:2] + src_pose.rotation[:2, :2] @ slot.nominal_local_xy_m
    z = scene.geometry.source_floor_z_m + float(scene.geometry.cookie_half_size_m[2])
    return Pose(np.array([xy[0], xy[1], z], dtype=np.float64), src_pose.rotation.copy())


class FieldSceneProvider:
    """按 FieldsConfig 对 oracle SceneState 注入噪声或替换为公开视觉估计。"""

    def __init__(self, config: FieldsConfig) -> None:
        self.config = config
        self._env: A3CookieTransferEnv | None = None
        self._sim_config: SimConfig | None = None
        self._rngs: dict[str, np.random.Generator] = {}
        self._episode_seed = 0
        self._pose_deltas: dict[str, Any] | None = None
        self._calibration: np.ndarray | None = None
        self._vision_cache: dict[str, Any] = {}

    def bind_env(self, env: A3CookieTransferEnv) -> None:
        self._env = env
        self._sim_config = env.config

    def reset(self, episode_seed: int | None = None) -> None:
        if episode_seed is not None:
            self._episode_seed = int(episode_seed)
        self._pose_deltas = None
        self._calibration = None
        self._vision_cache = {}
        self._rngs = {}
        case_tag = ""
        if self._env is not None:
            rand = getattr(self._env, "randomization_metadata", {}) or {}
            scenario = getattr(self._env, "scenario", "") or rand.get("scenario", "")
            profile = rand.get("profile", "")
            rows = (
                self._sim_config.cookie_transfer.target_rows
                if self._sim_config is not None
                else ""
            )
            case_tag = f"{scenario}:{profile}:{rows}"
        case_hash = int.from_bytes(hashlib.sha256(case_tag.encode()).digest()[:4], "little")
        for index, name in enumerate(FIELD_NAMES):
            seq = np.random.SeedSequence(
                [self.config.noise_seed, self._episode_seed, case_hash, index]
            )
            self._rngs[name] = np.random.default_rng(seq)

    def _ensure_pose_deltas(self, num_targets: int) -> dict[str, Any]:
        if self._pose_deltas is not None:
            return self._pose_deltas
        src_xy = np.zeros(2, dtype=np.float64)
        if self.config.source_xy.kind == SourceKind.NOISE and self.config.source_xy.level > 0:
            src_xy = self._rngs["source_xy"].normal(0.0, self.config.source_xy.level, size=2)
        src_yaw = 0.0
        if self.config.source_yaw.kind == SourceKind.NOISE and self.config.source_yaw.level > 0:
            src_yaw = float(self._rngs["source_yaw"].normal(0.0, self.config.source_yaw.level))

        tgt_xy = []
        tgt_yaw = []
        for _ in range(num_targets):
            if self.config.target_xy.kind == SourceKind.NOISE and self.config.target_xy.level > 0:
                dxy = self._rngs["target_xy"].normal(0.0, self.config.target_xy.level, size=2)
            else:
                dxy = np.zeros(2, dtype=np.float64)
            if self.config.target_yaw.kind == SourceKind.NOISE and self.config.target_yaw.level > 0:
                dyaw = float(self._rngs["target_yaw"].normal(0.0, self.config.target_yaw.level))
            else:
                dyaw = 0.0
            tgt_xy.append(dxy)
            tgt_yaw.append(dyaw)

        self._pose_deltas = {
            "source_xy": src_xy,
            "source_yaw": src_yaw,
            "target_xy": tuple(tgt_xy),
            "target_yaw": tuple(tgt_yaw),
        }
        return self._pose_deltas

    def _ensure_calibration(self, observation: Observation) -> np.ndarray:
        if self._calibration is not None:
            return self._calibration
        if self.config.wrist_calibration == "calibrate":
            from aiagentproject.rgb_calibration import calibrate_wrist

            self._calibration = calibrate_wrist(
                observation[LEFT_WRIST_IMAGE], np.asarray(observation[EEF_POSE][:7])
            )
        else:
            self._calibration = np.zeros(7, dtype=np.float64)
        return self._calibration

    def _update_pose_vision_cache(
        self, observation: Observation, request: ObserveRequest
    ) -> None:
        assert self._sim_config is not None
        cfg = self.config
        scope = request.scope
        need_src_pose = (
            (cfg.source_xy.kind == SourceKind.VISION or cfg.source_yaw.kind == SourceKind.VISION)
            and (scope in (ScanScope.ALL, ScanScope.SOURCE) or 0 not in self._vision_cache)
        )
        need_tgt_pose = (
            (cfg.target_xy.kind == SourceKind.VISION or cfg.target_yaw.kind == SourceKind.VISION)
            and (scope in (ScanScope.ALL, ScanScope.TARGET) or "targets" not in self._vision_cache)
        )
        if not (need_src_pose or need_tgt_pose):
            return

        calibration = self._ensure_calibration(observation)
        matches = _estimate_vision_poses(
            observation,
            self._sim_config,
            calibration,
            need_source_pose=need_src_pose,
            need_target_pose=need_tgt_pose,
        )
        if 0 in matches:
            self._vision_cache[0] = matches[0]
        if need_tgt_pose:
            self._vision_cache["targets"] = tuple(
                matches[index] for index in sorted(k for k in matches if k >= 1)
            )

    def _update_slot_vision_cache(
        self, observation: Observation, request: ObserveRequest, active_poses: tuple[Pose, ...]
    ) -> None:
        assert self._sim_config is not None
        cfg = self.config
        scope = request.scope
        need_src_slots = (
            cfg.source_presence.kind == SourceKind.VISION
            or cfg.source_tilt.kind == SourceKind.VISION
        ) and (scope in (ScanScope.ALL, ScanScope.SOURCE) or "source_slots" not in self._vision_cache)
        need_tgt_slots = cfg.target_occupancy.kind == SourceKind.VISION and (
            scope in (ScanScope.ALL, ScanScope.TARGET) or "target_slots" not in self._vision_cache
        )
        if not (need_src_slots or need_tgt_slots):
            return

        calibration = self._ensure_calibration(observation)
        source_slots, target_slots = _estimate_vision_slots(
            observation, self._sim_config, calibration, active_poses
        )
        if need_src_slots:
            self._vision_cache["source_slots"] = source_slots
        if need_tgt_slots:
            self._vision_cache["target_slots"] = target_slots

    def _compute_source_pose(self, scene: SceneState, deltas: dict[str, Any]) -> Pose:
        old_pose = scene.source.pose
        new_xy = None
        new_yaw = None
        if self.config.source_xy.kind == SourceKind.NOISE and self.config.source_xy.level > 0:
            new_xy = old_pose.position_m[:2] + deltas["source_xy"]
        elif self.config.source_xy.kind == SourceKind.VISION:
            new_xy = self._vision_cache[0].xy
        if self.config.source_yaw.kind == SourceKind.NOISE and self.config.source_yaw.level > 0:
            new_yaw = old_pose.yaw_rad + deltas["source_yaw"]
        elif self.config.source_yaw.kind == SourceKind.VISION:
            new_yaw = self._vision_cache[0].yaw
        return _box_pose_with_xy_yaw(old_pose, new_xy, new_yaw)

    def _compute_target_poses(
        self, scene: SceneState, deltas: dict[str, Any]
    ) -> tuple[Pose, ...]:
        cfg = self.config
        vis_targets = self._vision_cache.get("targets")
        poses: list[Pose] = []
        for idx, box in enumerate(scene.targets):
            old_pose = box.pose
            new_xy = None
            new_yaw = None
            if cfg.target_xy.kind == SourceKind.NOISE and cfg.target_xy.level > 0:
                new_xy = old_pose.position_m[:2] + deltas["target_xy"][idx]
            elif cfg.target_xy.kind == SourceKind.VISION and vis_targets is not None:
                new_xy = vis_targets[idx].xy
            if cfg.target_yaw.kind == SourceKind.NOISE and cfg.target_yaw.level > 0:
                new_yaw = old_pose.yaw_rad + deltas["target_yaw"][idx]
            elif cfg.target_yaw.kind == SourceKind.VISION and vis_targets is not None:
                new_yaw = vis_targets[idx].yaw
            poses.append(_box_pose_with_xy_yaw(old_pose, new_xy, new_yaw))
        return tuple(poses)

    def _transform_source_slots(
        self, scene: SceneState, old_pose: Pose, new_pose: Pose
    ) -> tuple[SourceSlot, ...]:
        cfg = self.config
        pose_changed = (
            not np.array_equal(old_pose.position_m, new_pose.position_m)
            or not np.array_equal(old_pose.rotation, new_pose.rotation)
        )
        vis_slots = self._vision_cache.get("source_slots")
        rng_pres = self._rngs["source_presence"]
        rng_tilt = self._rngs["source_tilt"]

        updated: list[SourceSlot] = []
        for slot in scene.source.slots:
            cp = (
                _rigid_cookie_pose(old_pose, new_pose, slot.cookie_pose)
                if pose_changed and slot.cookie_pose is not None
                else slot.cookie_pose
            )
            presence = slot.presence
            tilt_rad = slot.tilt_rad
            tilt_class = slot.tilt_class

            if cfg.source_presence.kind == SourceKind.VISION and vis_slots is not None:
                vis_pres, _ = vis_slots[slot.key]
                if vis_pres == Presence.EMPTY:
                    presence = Presence.EMPTY
                    cp, tilt_rad, tilt_class = None, None, TiltClass.UNKNOWN
                elif vis_pres == Presence.UNKNOWN:
                    presence = Presence.UNKNOWN
                    cp, tilt_rad, tilt_class = None, None, TiltClass.UNKNOWN
                else:
                    presence = Presence.OCCUPIED
                    if cp is None:
                        cp = _nominal_source_cookie_pose(new_pose, slot, scene)
                        tilt_rad, tilt_class = 0.0, TiltClass.UPRIGHT
            elif (
                cfg.source_presence.kind == SourceKind.NOISE
                and cfg.source_presence.level > 0
                and presence in (Presence.EMPTY, Presence.OCCUPIED)
            ):
                if rng_pres.random() < cfg.source_presence.level:
                    if presence == Presence.OCCUPIED:
                        presence = Presence.EMPTY
                        cp, tilt_rad, tilt_class = None, None, TiltClass.UNKNOWN
                    else:
                        presence = Presence.OCCUPIED
                        cp = _nominal_source_cookie_pose(new_pose, slot, scene)
                        tilt_rad, tilt_class = 0.0, TiltClass.UPRIGHT

            if presence == Presence.OCCUPIED:
                if cfg.source_tilt.kind == SourceKind.VISION and vis_slots is not None:
                    _, vis_tilt = vis_slots[slot.key]
                    tilt_class = vis_tilt
                    tilt_rad = None
                elif cfg.source_tilt.kind == SourceKind.NOISE and cfg.source_tilt.level > 0:
                    effective_tilt = (
                        classify_tilt(tilt_rad) if tilt_rad is not None else tilt_class
                    )
                    if (
                        effective_tilt == TiltClass.EXCLUDED
                        and rng_tilt.random() < cfg.source_tilt.level
                    ):
                        # planner.py 会优先看 tilt_rad，因此必须同时清零 tilt_rad 并拉直矩阵。
                        tilt_rad = None
                        tilt_class = TiltClass.UPRIGHT
                        if cp is not None:
                            cp = Pose(cp.position_m, new_pose.rotation.copy())

            updated.append(
                replace(
                    slot,
                    presence=presence,
                    cookie_pose=cp,
                    tilt_rad=tilt_rad,
                    tilt_class=tilt_class,
                )
            )
        return tuple(updated)

    def _transform_targets(
        self, scene: SceneState, target_poses: tuple[Pose, ...]
    ) -> tuple[TargetBox, ...]:
        cfg = self.config
        vis_slots_list = self._vision_cache.get("target_slots")
        rng_occ = self._rngs["target_occupancy"]
        updated_boxes: list[TargetBox] = []

        for idx, (box, new_pose) in enumerate(zip(scene.targets, target_poses, strict=True)):
            if cfg.target_occupancy.kind == SourceKind.ORACLE or (
                cfg.target_occupancy.kind == SourceKind.NOISE and cfg.target_occupancy.level == 0
            ):
                new_slots = box.slots
            else:
                vis_box_slots = vis_slots_list[idx] if vis_slots_list is not None else None
                slot_list: list[TargetSlot] = []
                for slot in box.slots:
                    occ, upright = slot.occupancy, slot.upright
                    if cfg.target_occupancy.kind == SourceKind.VISION and vis_box_slots is not None:
                        vis_occ, _ = vis_box_slots[slot.key]
                        occ = vis_occ
                        upright = True if occ == Presence.OCCUPIED else None
                    elif (
                        cfg.target_occupancy.kind == SourceKind.NOISE
                        and cfg.target_occupancy.level > 0
                        and occ in (Presence.EMPTY, Presence.OCCUPIED)
                    ):
                        if rng_occ.random() < cfg.target_occupancy.level:
                            if occ == Presence.OCCUPIED:
                                occ, upright = Presence.EMPTY, None
                            else:
                                occ, upright = Presence.OCCUPIED, True
                    slot_list.append(replace(slot, occupancy=occ, upright=upright))
                new_slots = tuple(slot_list)

            updated_boxes.append(replace(box, pose=new_pose, slots=new_slots))
        return tuple(updated_boxes)

    def observe(self, observation: Observation, request: ObserveRequest) -> SceneUpdate:
        if self._env is None:
            raise RuntimeError("请先通过 bind_env 绑定仿真环境")
        scene = read_scene(self._env)
        if self.config.is_pure_oracle():
            return SceneUpdate(scene)

        if self.config.uses_vision():
            self._update_pose_vision_cache(observation, request)
        deltas = self._ensure_pose_deltas(len(scene.targets))
        new_src_pose = self._compute_source_pose(scene, deltas)
        new_tgt_poses = self._compute_target_poses(scene, deltas)
        if self.config.uses_vision():
            self._update_slot_vision_cache(
                observation, request, (new_src_pose, *new_tgt_poses)
            )
        new_src_slots = self._transform_source_slots(scene, scene.source.pose, new_src_pose)
        new_targets = self._transform_targets(scene, new_tgt_poses)
        return SceneUpdate(
            SceneState(SourceBox(new_src_pose, new_src_slots), new_targets, scene.geometry)
        )


class FieldPolicy(StateMachinePolicy):
    """支持逐字段配置来源的状态机策略外壳。"""

    def __init__(
        self,
        config: FieldsConfig,
        params: SkillParams | None = None,
        checks: CheckParams | None = None,
    ) -> None:
        self.fields_config = config
        self._field_provider = FieldSceneProvider(config)
        super().__init__(self._field_provider, params=params, checks=checks)

    def bind_env(self, env: A3CookieTransferEnv) -> None:
        self._field_provider.bind_env(env)

    def reset(self, context: Any = None) -> None:
        episode_seed = int(getattr(context, "seed", 0) or 0)
        super().reset(context)
        self._field_provider.reset(episode_seed)

    def close(self) -> None:
        super().close()
        self._field_provider._env = None


def make_policy(
    sources: FieldsConfig | str | dict[str, Any] | None = None,
    *,
    noise_seed: int = 0,
    wrist_calibration: Literal["nominal", "calibrate"] = "nominal",
    params: SkillParams | None = None,
    checks: CheckParams | None = None,
    **field_overrides: FieldSource | str,
) -> FieldPolicy:
    """按字段来源配置构造状态机策略；无参时读取环境配置或默认纯 oracle。"""
    if sources is None and not field_overrides and noise_seed == 0:
        env_spec = os.environ.get(ENV_FIELDS_SPEC)
        if env_spec:
            return FieldPolicy(parse_fields_spec(env_spec), params=params, checks=checks)
        return FieldPolicy(
            FieldsConfig(wrist_calibration=wrist_calibration), params=params, checks=checks
        )

    if isinstance(sources, FieldsConfig):
        cfg = sources
    elif sources is not None:
        cfg = parse_fields_spec(sources)
    else:
        cfg = FieldsConfig()

    updates: dict[str, Any] = {}
    if noise_seed != 0:
        updates["noise_seed"] = int(noise_seed)
    if wrist_calibration != "nominal":
        updates["wrist_calibration"] = wrist_calibration
    for key, val in field_overrides.items():
        updates[key] = parse_field_source(key, val)
    if updates:
        cfg = replace(cfg, **updates)
    return FieldPolicy(cfg, params=params, checks=checks)


def make_policy_from_env() -> FieldPolicy:
    """子进程入口：强制读取 AIAGENT_FIELDS_SPEC，防止静默退回纯 oracle。"""
    spec = os.environ.get(ENV_FIELDS_SPEC)
    if not spec or not spec.strip():
        raise ValueError(f"必须设置环境变量 {ENV_FIELDS_SPEC} 才能使用 make_policy_from_env")
    return FieldPolicy(parse_fields_spec(spec))


def make_oracle_control_policy() -> FieldPolicy:
    return FieldPolicy(FieldsConfig())


def make_vision_source_xy_policy() -> FieldPolicy:
    return FieldPolicy(FieldsConfig(source_xy=FieldSource(SourceKind.VISION)))


def make_vision_box_poses_policy() -> FieldPolicy:
    return FieldPolicy(
        FieldsConfig(
            source_xy=FieldSource(SourceKind.VISION),
            target_xy=FieldSource(SourceKind.VISION),
            target_yaw=FieldSource(SourceKind.VISION),
        )
    )


def make_vision_target_yaw_policy() -> FieldPolicy:
    return FieldPolicy(FieldsConfig(target_yaw=FieldSource(SourceKind.VISION)))


# ---------------------------------------------------------------------------
# 并发配额计算、队列运行与 P9 同种子配对工具
# ---------------------------------------------------------------------------


def _is_sim_cmd(cmd: str) -> bool:
    return any(pattern in cmd for pattern in SIM_PROCESS_PATTERNS)


def parse_ps_output(output: str, self_pid: int) -> int:
    """从 ps -eo pid,ppid,args 输出估算外部占用的仿真 worker 数，排除本进程树。"""
    children: dict[int, list[int]] = {}
    rows: dict[int, tuple[int, str]] = {}
    for line in output.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        pid, ppid, cmd = int(parts[0]), int(parts[1]), parts[2]
        rows[pid] = (ppid, cmd)
        children.setdefault(ppid, []).append(pid)

    descendants = {self_pid}
    stack = [self_pid]
    while stack:
        current = stack.pop()
        for child in children.get(current, ()):
            if child not in descendants:
                descendants.add(child)
                stack.append(child)

    external = {pid: pair for pid, pair in rows.items() if pid not in descendants}

    def has_sim_ancestor(pid: int) -> bool:
        cur = external[pid][0]
        visited = {pid}
        while cur in external and cur not in visited:
            visited.add(cur)
            if _is_sim_cmd(external[cur][1]):
                return True
            cur = external[cur][0]
        return False

    roots = [pid for pid, (_, cmd) in external.items() if _is_sim_cmd(cmd) and not has_sim_ancestor(pid)]

    def count_worker_leaves(root_pid: int) -> int:
        # 跳过 uv run 外壳与主 python 包装层，只统计多进程池的真实 worker 进程
        leaves = 0
        subtree = [root_pid]
        visited = {root_pid}
        non_uv_roots = 0
        while subtree:
            cur = subtree.pop()
            _, cur_cmd = external[cur]
            sub_sim = [
                c for c in children.get(cur, ()) if c in external and _is_sim_cmd(external[c][1])
            ]
            if not cur_cmd.lstrip().startswith("uv "):
                non_uv_roots += 1
            if not sub_sim:
                leaves += 1
            else:
                for c in sub_sim:
                    if c not in visited:
                        visited.add(c)
                        subtree.append(c)
        return max(1, leaves if non_uv_roots > 1 else 1)

    root_quotas: dict[int, int] = {}
    for root in roots:
        _, cmd = external[root]
        m = re.search(r"--workers\s+(\d+)", cmd)
        declared = int(m.group(1)) if m else (2 if "recover.py" in cmd else 1)
        root_quotas[root] = max(declared, count_worker_leaves(root))

    # 若外部用 xargs -P N 启动单回合脚本，按其声明配额与子树已统计算法取最大，不重复相加
    accounted_via_xargs: set[int] = set()
    total = 0
    for pid, (_, cmd) in external.items():
        if "xargs" in cmd and any(t in cmd for t in ("benchmark_cookie_batch_cli", "run_case")):
            m = re.search(r"-P\s*(\d+)", cmd)
            if not m:
                continue
            xargs_sub = set()
            q = [pid]
            while q:
                cur = q.pop()
                for c in children.get(cur, ()):
                    if c in external and c not in xargs_sub:
                        xargs_sub.add(c)
                        q.append(c)
            sub_roots = [r for r in roots if r in xargs_sub]
            accounted_via_xargs.update(sub_roots)
            total += max(int(m.group(1)), sum(root_quotas[r] for r in sub_roots))

    total += sum(quota for r, quota in root_quotas.items() if r not in accounted_via_xargs)
    return total


def available_workers(max_total: int = 22, max_self: int = 20) -> tuple[int, int]:
    """返回 (本轮可用 worker 数, 外部检测到的占用配额)。"""
    try:
        proc = subprocess.run(
            ["ps", "-eo", "pid,ppid,args"],
            capture_output=True,
            text=True,
            check=True,
        )
        external = parse_ps_output(proc.stdout, os.getpid())
    except (OSError, subprocess.CalledProcessError):
        external = 0
    allowed = min(max_self, max(1, max_total - external))
    return allowed, external


def _portable_protocol_hashes() -> tuple[dict[str, str], dict[str, str]]:
    return course_eval._protocol_hashes()


def _normalize_hashes(hashes: dict[str, str]) -> dict[str, str]:
    return {key.replace("\\", "/"): value for key, value in hashes.items()}


def _episode_identity(row: dict[str, Any]) -> dict[str, Any]:
    """提取回合初态不变场景参数（不含回合结束后的自由体终态坐标）。"""
    rand = row.get("randomization", {})
    keys = (
        "profile",
        "seed",
        "protocol",
        "scenario",
        "source_bin_position",
        "target_bin_position",
        "target_bin_quaternion",
        "cookie_positions",
        "cookie_quaternions",
        "cameras",
        "light_diffuse",
        "cookie_color",
        "parameters",
        "removed_columns",
        "gap_rows_zero_based",
        "remaining_row_starts_zero_based",
        "tilted_cookie_ids",
        "lean_column",
        "lean_sign",
        "prefilled_cookie_ids",
        "prefilled_slot_ids",
        "target_bin_world_position_m",
        "spare_target_bin_world_position_m",
    )
    identity: dict[str, Any] = {
        "rand": {k: rand[k] for k in keys if k in rand},
    }
    if "source_bin_position" not in rand and "source_bin_pos" in row:
        identity["source_bin_pos"] = row["source_bin_pos"]
    return identity


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        tmp_path.replace(path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def assemble_report(
    episodes_dir: Path,
    *,
    cohort: str,
    policy_label: str,
    seed_start: int = 20000,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """将单回合 JSON 目录组装为与 course_eval 兼容的报告结构。"""
    specs = COHORTS[cohort]
    _, portable_hashes = _portable_protocol_hashes()
    tasks: dict[str, Any] = {}
    for task, profile, case_id, group, count, max_steps in specs:
        rows = []
        for offset in range(count):
            seed = seed_start + offset
            ep_path = episodes_dir / f"{case_id}-{seed}.json"
            if not ep_path.is_file():
                if allow_partial:
                    continue
                raise FileNotFoundError(f"缺少回合结果文件：{ep_path}")
            payload = _read_json(ep_path)
            meta = payload["run"]
            if meta.get("protocol_sources_changed_during_run") is not False:
                raise ValueError(f"{ep_path.name} 运行期间协议源码发生变化")
            raw_ep_hashes = _normalize_hashes(meta["scenario_protocol"]["source_sha256"])
            raw_cur, portable_cur = _portable_protocol_hashes()
            common = raw_cur.keys() & raw_ep_hashes.keys()
            if not common or any(
                raw_ep_hashes[k] not in (raw_cur[k], portable_cur[k]) for k in common
            ):
                raise ValueError(f"{ep_path.name} 协议源码 SHA256 与当前不一致")
            row = dict(payload["episodes"][0])
            rows.append(row)
        if rows:
            tasks[case_id] = {
                "task": task,
                "profile": profile,
                "group": group,
                "episodes_requested": count,
                "max_steps": max_steps,
                "episodes": rows,
            }
    return {
        "protocol": course_eval.PROTOCOL,
        "assessment_plan": course_eval.FULL,
        "is_standard_assessment": False,
        "policy": policy_label,
        "seed_start": seed_start,
        "protocol_source_sha256": portable_hashes,
        "tasks": tasks,
    }


def pair_with_baseline(
    candidate: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    """与基线同种子配对，核对场景参数并汇总胜平负及掉分回合详情。"""
    cand_rows = {
        (case, row["seed"]): row
        for case, spec in candidate["tasks"].items()
        for row in spec["episodes"]
    }
    base_rows = {
        (case, row["seed"]): row
        for case, spec in baseline["tasks"].items()
        for row in spec["episodes"]
    }
    common_keys = sorted(cand_rows.keys() & base_rows.keys())
    if not common_keys:
        raise ValueError("候选报告与基线之间没有可配对的 (case, seed)")

    # 构造只含公共组合的切片以通过 course_eval.compare_reports。
    base_subset = {
        **baseline,
        "tasks": {
            case: {
                **baseline["tasks"][case],
                "episodes": [
                    r
                    for r in baseline["tasks"][case]["episodes"]
                    if (case, r["seed"]) in cand_rows
                ],
            }
            for case in candidate["tasks"]
            if case in baseline["tasks"]
        },
    }
    comp = course_eval.compare_reports(candidate, base_subset)

    scene_mismatches = []
    dropped = []
    wins = ties = losses = 0
    cand_succ = base_succ = 0
    cand_cookies = base_cookies = 0
    cand_steps = []
    base_steps = []

    for case, seed in common_keys:
        c = cand_rows[(case, seed)]
        b = base_rows[(case, seed)]
        c_id = _episode_identity(c)
        b_id = _episode_identity(b)
        if c_id != b_id:
            scene_mismatches.append({"case": case, "seed": seed, "cand": c_id, "base": b_id})
        c_rank = (bool(c["success"]), int(c.get("cookies_in_target", c["score"])))
        b_rank = (bool(b["success"]), int(b.get("cookies_in_target", b["score"])))
        if c_rank > b_rank:
            wins += 1
        elif c_rank == b_rank:
            ties += 1
        else:
            losses += 1
            dropped.append(
                {
                    "case": case,
                    "seed": seed,
                    "cand_success": bool(c["success"]),
                    "base_success": bool(b["success"]),
                    "cand_score": int(c.get("cookies_in_target", c["score"])),
                    "base_score": int(b.get("cookies_in_target", b["score"])),
                    "cand_steps": int(c["steps"]),
                    "base_steps": int(b["steps"]),
                    "cand_phase": c.get("phase", ""),
                    "cand_failure": c.get("failure_reason"),
                }
            )
        cand_succ += int(bool(c["success"]))
        base_succ += int(bool(b["success"]))
        cand_cookies += int(c.get("cookies_in_target", c["score"]))
        base_cookies += int(b.get("cookies_in_target", b["score"]))
        cand_steps.append(int(c["steps"]))
        base_steps.append(int(b["steps"]))

    if scene_mismatches:
        first = scene_mismatches[0]
        raise ValueError(
            f"检测到 {len(scene_mismatches)} 个配对场景参数不一致，首例：{first['case']}#{first['seed']}"
        )

    return {
        "candidate_policy": candidate["policy"],
        "baseline_policy": baseline["policy"],
        "paired_episodes": len(common_keys),
        "candidate_successes": cand_succ,
        "baseline_successes": base_succ,
        "success_delta": cand_succ - base_succ,
        "cookies_delta": cand_cookies - base_cookies,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_steps": float(np.mean(cand_steps)),
        "baseline_mean_steps": float(np.mean(base_steps)),
        "dropped_rounds": dropped,
        "by_task": comp["tasks"],
        "compare_markdown": course_eval.compare_markdown(comp),
    }


def _run_single_episode(
    *,
    task: str,
    profile: str,
    seed: int,
    policy_spec: str,
    env_spec: str | None,
    dest: Path,
) -> float:
    if dest.is_file():
        try:
            payload = _read_json(dest)
            if payload.get("episodes"):
                return float(payload["episodes"][0].get("wall_seconds", 0.0))
        except (OSError, ValueError, KeyError, IndexError):
            dest.unlink(missing_ok=True)

    env = os.environ.copy()
    if env_spec is not None:
        env[ENV_FIELDS_SPEC] = env_spec
    t0 = time.monotonic()
    with TemporaryDirectory(prefix="fields-ep-", dir=dest.parent) as tmp:
        tmp_out = Path(tmp) / "ep.json"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            course_eval.BATCH_MODULE,
            "--protocol",
            course_eval.PROTOCOL,
            "--policy",
            policy_spec,
            "--task",
            task,
            "--profile",
            profile,
            "--episodes",
            "1",
            "--seed-start",
            str(seed),
            "--workers",
            "1",
            "--output",
            str(tmp_out),
        ]
        proc = subprocess.run(cmd, check=False, env=env, capture_output=True, text=True)
        log_text = f"=== {task}@{profile}-{seed} rc={proc.returncode} ===\n"
        if proc.stdout:
            log_text += proc.stdout
        if proc.stderr:
            log_text += f"[stderr]\n{proc.stderr}"
        if proc.returncode != 0:
            raise RuntimeError(
                f"{task}@{profile}-{seed} 退出码 {proc.returncode}:\n{log_text[-1200:]}"
            )
        data = _read_json(tmp_out)
        if not data.get("episodes"):
            raise RuntimeError(f"{task}@{profile}-{seed} 输出缺少 episodes")
        tmp_out.replace(dest)
        return time.monotonic() - t0


def run_arm(
    output_dir: Path,
    *,
    cohort: str,
    policy_spec: str,
    policy_label: str,
    env_spec: str | None = None,
    baseline_path: Path | None = None,
    seed_start: int = 20000,
    workers: int | None = None,
    max_total: int = 22,
    max_self: int = 20,
) -> dict[str, Any]:
    """以原子落盘和动态并发运行单个配置队列，完成后生成报告与配对摘要。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir = output_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"

    if workers is None:
        chosen_workers, external = available_workers(max_total=max_total, max_self=max_self)
    else:
        chosen_workers, external = max(1, workers), -1

    jobs: list[tuple[str, str, str, int]] = []
    for task, profile, case_id, _, count, _ in COHORTS[cohort]:
        for offset in range(count):
            jobs.append((task, profile, case_id, seed_start + offset))

    _write_json(
        output_dir / "config.json",
        {
            "cohort": cohort,
            "policy_spec": policy_spec,
            "policy_label": policy_label,
            "env_spec": env_spec,
            "seed_start": seed_start,
            "workers": chosen_workers,
            "external_detected": external,
            "total_episodes": len(jobs),
        },
    )

    log_lock = Lock()

    def log(msg: str) -> None:
        stamp = datetime.now(PST).strftime("%Y-%m-%d %H:%M:%S %Z")
        line = f"[{stamp}] {msg}"
        with log_lock:
            print(line, flush=True)
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")

    log(
        f"start arm={policy_label} cohort={cohort} episodes={len(jobs)} "
        f"workers={chosen_workers} external={external}"
    )
    t_arm = time.monotonic()
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=chosen_workers) as pool:
        future_map = {
            pool.submit(
                _run_single_episode,
                task=task,
                profile=profile,
                seed=seed,
                policy_spec=policy_spec,
                env_spec=env_spec,
                dest=episodes_dir / f"{case_id}-{seed}.json",
            ): (case_id, seed)
            for task, profile, case_id, seed in jobs
        }
        for done_count, future in enumerate(as_completed(future_map), 1):
            case_id, seed = future_map[future]
            try:
                sec = future.result()
                log(f"[{done_count}/{len(jobs)}] done {case_id}-{seed} ({sec:.1f}s)")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{case_id}-{seed}: {exc}")
                log(f"[{done_count}/{len(jobs)}] FAIL {case_id}-{seed}: {exc}")

    if failures:
        raise RuntimeError(f"{policy_label} 有 {len(failures)} 个回合失败：{failures[0]}")

    wall_s = time.monotonic() - t_arm
    report = assemble_report(
        episodes_dir, cohort=cohort, policy_label=policy_label, seed_start=seed_start
    )
    _write_json(output_dir / "report.json", report)

    table = course_eval.summarize(report)
    _write_json(output_dir / "table.json", table)
    (output_dir / "table.md").write_text(course_eval.table_markdown(table), encoding="utf-8")

    summary: dict[str, Any] = {
        "policy_label": policy_label,
        "env_spec": env_spec,
        "cohort": cohort,
        "workers": chosen_workers,
        "external_detected": external,
        "wall_seconds": round(wall_s, 2),
        "completed": table["summary"]["total"]["completed"],
        "expected": table["summary"]["total"]["expected"],
        "successes": table["summary"]["total"]["successes"],
        "mean_cookies": table["summary"]["total"]["mean_cookies_in_target"],
        "mean_steps": table["summary"]["total"]["mean_steps"],
    }
    if baseline_path is not None:
        baseline = _read_json(baseline_path)
        pair = pair_with_baseline(report, baseline)
        _write_json(output_dir / "compare_p9.json", pair)
        (output_dir / "compare_p9.md").write_text(pair["compare_markdown"], encoding="utf-8")
        summary.update(
            {
                "baseline_successes": pair["baseline_successes"],
                "success_delta": pair["success_delta"],
                "cookies_delta": pair["cookies_delta"],
                "wins": pair["wins"],
                "ties": pair["ties"],
                "losses": pair["losses"],
                "dropped_rounds": pair["dropped_rounds"],
            }
        )
    _write_json(output_dir / "summary.json", summary)
    log(
        f"finish arm={policy_label} wall={wall_s:.1f}s "
        f"succ={summary['successes']}/{summary['completed']}"
    )
    return summary


def build_overnight_arms() -> list[tuple[str, str, str, str]]:
    """返回 (arm_id, field, level_label, env_spec) 列表，共 20 组 dev80。"""
    arms: list[tuple[str, str, str, str]] = [
        ("control_oracle", "control", "oracle", "oracle"),
    ]
    for lvl in ("0.5mm", "1mm", "2mm"):
        arms.append((f"source_xy_{lvl}", "source_xy", lvl, f"source_xy=noise:{lvl}"))
    for lvl in ("1mm", "2mm", "4mm"):
        arms.append((f"target_xy_{lvl}", "target_xy", lvl, f"target_xy=noise:{lvl}"))
    for lvl in ("0.5deg", "1deg", "2deg"):
        arms.append((f"target_yaw_{lvl}", "target_yaw", lvl, f"target_yaw=noise:{lvl}"))
    for lvl in ("1%", "3%", "10%", "100%"):
        tag = lvl.replace("%", "pct")
        arms.append((f"source_tilt_{tag}", "source_tilt", lvl, f"source_tilt=noise:{lvl}"))
    for lvl in ("1%", "3%", "10%"):
        tag = lvl.replace("%", "pct")
        arms.append(
            (f"source_presence_{tag}", "source_presence", lvl, f"source_presence=noise:{lvl}")
        )
    for lvl in ("1%", "3%", "10%"):
        tag = lvl.replace("%", "pct")
        arms.append(
            (f"target_occupancy_{tag}", "target_occupancy", lvl, f"target_occupancy=noise:{lvl}")
        )
    return arms


def build_smoke_arms() -> list[tuple[str, str, str, str]]:
    return [
        ("source_xy_2mm", "source_xy", "2mm", "source_xy=noise:2mm"),
        ("source_xy_8mm", "source_xy", "8mm", "source_xy=noise:8mm"),
    ]


def _tolerance_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """按严格成功降幅 <= 1 回合的规则提取各字段连续通过的最大噪声水平。"""
    by_field: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        if row["field"] == "control":
            continue
        by_field.setdefault(row["field"], []).append(row)
    tolerances: dict[str, str] = {}
    for field, rows in by_field.items():
        ordered = sorted(
            rows,
            key=lambda r: parse_field_source(field, f"noise:{r['level']}").level,
        )
        passed = None
        for row in ordered:
            if row.get("success_delta", 0) >= -1:
                passed = row["level"]
            else:
                break
        tolerances[field] = passed if passed is not None else f"<{ordered[0]['level']}"
    return tolerances


def _write_sweep_summary(
    sweep_dir: Path,
    results: list[dict[str, Any]],
    conditional_vision: dict[str, Any] | None = None,
) -> None:
    tolerances = _tolerance_summary(results)
    payload: dict[str, Any] = {"arms": results, "tolerances_le_1_drop": tolerances}
    if conditional_vision is not None:
        payload["conditional_vision_box_poses"] = conditional_vision
    _write_json(sweep_dir / "summary.json", payload)

    lines = [
        "# SceneState 字段敏感性扫描汇总",
        "",
        "| 组 | 字段 | 水平 | 严格成功 | 相对 P9 差值 | W / T / L | 均分 | 均步 | worker | 耗时(s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        wtl = f"{r.get('wins', '-')} / {r.get('ties', '-')} / {r.get('losses', '-')}"
        lines.append(
            "| "
            + " | ".join(
                [
                    r["arm_id"],
                    r["field"],
                    r["level"],
                    f"{r['successes']}/{r['completed']}",
                    f"{r.get('success_delta', 0):+d}",
                    wtl,
                    f"{r['mean_cookies']:.2f}",
                    f"{r['mean_steps']:.1f}",
                    str(r["workers"]),
                    f"{r['wall_seconds']:.1f}",
                ]
            )
            + " |"
        )
    lines.extend(["", "## 闭环容忍度（降幅 ≤ 1 回合）", ""])
    for field, lvl in tolerances.items():
        lines.append(f"- `{field}`: {lvl}")
    if conditional_vision is not None:
        lines.extend(
            [
                "",
                "## 条件视觉组（source_xy + target_xy + target_yaw）",
                "",
                f"- 状态：{conditional_vision.get('status')}",
            ]
        )
    (sweep_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_sweep(
    sweep_dir: Path,
    *,
    baseline_path: Path,
    mode: str,
    max_total: int = 22,
    max_self: int = 20,
    workers: int | None = None,
    conditional_vision_box_poses: Path | None = None,
) -> dict[str, Any]:
    sweep_dir.mkdir(parents=True, exist_ok=True)
    if mode == "smoke":
        cohort = "screen_a"
        arms = build_smoke_arms()
    elif mode == "overnight":
        cohort = "dev80"
        arms = build_overnight_arms()
    else:
        raise ValueError(f"未知 sweep 模式：{mode!r}")

    policy_spec = "aiagentproject.state_machine.fields:make_policy_from_env"
    results: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    for arm_id, field, level, env_spec in arms:
        arm_dir = sweep_dir / "runs" / arm_id
        summary_file = arm_dir / "summary.json"
        if summary_file.is_file():
            existing = _read_json(summary_file)
            if (
                existing.get("completed") == existing.get("expected")
                and (arm_dir / "compare_p9.json").is_file()
            ):
                row = {"arm_id": arm_id, "field": field, "level": level, **existing}
                results.append(row)
                by_id[arm_id] = row
                continue

        summary = run_arm(
            arm_dir,
            cohort=cohort,
            policy_spec=policy_spec,
            policy_label=f"fields({env_spec})",
            env_spec=env_spec,
            baseline_path=baseline_path,
            workers=workers,
            max_total=max_total,
            max_self=max_self,
        )
        row = {"arm_id": arm_id, "field": field, "level": level, **summary}
        results.append(row)
        by_id[arm_id] = row
        _write_sweep_summary(sweep_dir, results)

    cond_info: dict[str, Any] | None = None
    if conditional_vision_box_poses is not None:
        xy_ok = by_id.get("target_xy_1mm", {}).get("success_delta", -99) >= -1
        yaw_ok = by_id.get("target_yaw_1deg", {}).get("success_delta", -99) >= -1
        if xy_ok and yaw_ok:
            cond_summary = run_arm(
                conditional_vision_box_poses,
                cohort="basic60",
                policy_spec="aiagentproject.state_machine.fields:make_vision_box_poses_policy",
                policy_label="vision(source_xy+target_xy+target_yaw)",
                baseline_path=baseline_path,
                workers=workers,
                max_total=max_total,
                max_self=max_self,
            )
            cond_info = {"status": "completed", **cond_summary}
        else:
            cond_info = {
                "status": "skipped",
                "target_xy_1mm_delta": by_id.get("target_xy_1mm", {}).get("success_delta"),
                "target_yaw_1deg_delta": by_id.get("target_yaw_1deg", {}).get("success_delta"),
            }
    _write_sweep_summary(sweep_dir, results, conditional_vision=cond_info)
    return _read_json(sweep_dir / "summary.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    snap = sub.add_parser("snapshot-baseline", help="汇总单回合目录为基线报告")
    snap.add_argument("episodes_dir", type=Path)
    snap.add_argument("--cohort", default="dev80", choices=tuple(COHORTS))
    snap.add_argument("--policy", default="aiagentproject.state_machine.oracle:make_oracle_policy")
    snap.add_argument("--output", type=Path, required=True)

    arm = sub.add_parser("run-arm", help="运行单个队列配置并配对")
    arm.add_argument("output_dir", type=Path)
    arm.add_argument("--cohort", required=True, choices=tuple(COHORTS))
    arm.add_argument("--policy-spec", required=True)
    arm.add_argument("--policy-label", required=True)
    arm.add_argument("--env-spec", default=None)
    arm.add_argument("--baseline", type=Path, default=None)
    arm.add_argument("--workers", type=int, default=None)
    arm.add_argument("--max-total", type=int, default=22)
    arm.add_argument("--max-self", type=int, default=20)

    swp = sub.add_parser("sweep", help="执行筛选集冒烟或跨夜全量敏感性扫描")
    swp.add_argument("sweep_dir", type=Path)
    swp.add_argument("--baseline", type=Path, required=True)
    swp.add_argument("--mode", required=True, choices=("smoke", "overnight"))
    swp.add_argument("--workers", type=int, default=None)
    swp.add_argument("--max-total", type=int, default=22)
    swp.add_argument("--max-self", type=int, default=20)
    swp.add_argument("--conditional-vision-box-poses", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "snapshot-baseline":
        report = assemble_report(
            args.episodes_dir, cohort=args.cohort, policy_label=args.policy
        )
        _write_json(args.output, report)
        with args.output.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        print(json.dumps({"output": str(args.output), "sha256": digest}, ensure_ascii=False))
    elif args.cmd == "run-arm":
        summary = run_arm(
            args.output_dir,
            cohort=args.cohort,
            policy_spec=args.policy_spec,
            policy_label=args.policy_label,
            env_spec=args.env_spec,
            baseline_path=args.baseline,
            workers=args.workers,
            max_total=args.max_total,
            max_self=args.max_self,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        summary = run_sweep(
            args.sweep_dir,
            baseline_path=args.baseline,
            mode=args.mode,
            workers=args.workers,
            max_total=args.max_total,
            max_self=args.max_self,
            conditional_vision_box_poses=args.conditional_vision_box_poses,
        )
        print(json.dumps(summary["tolerances_le_1_drop"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
