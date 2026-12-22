"""只使用公开观测和课程公开几何的全视觉状态机入口。"""

from __future__ import annotations

import os
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from a3_dual_arm_sim.config import SimConfig, load_config
from a3_dual_arm_sim.contracts import EEF_POSE, FRONT_IMAGE, LEFT_WRIST_IMAGE
from a3_dual_arm_sim.paths import resource_root

from aiagentproject.rgb_calibration import calibrate_wrist, wrist_camera
from aiagentproject.rgb_geometry import camera, colored, plane
from aiagentproject.vision.estimators import locate_rim, templates
from aiagentproject.vision.refine import _NOMINAL_PAD_FIT

from .scene_state import Observation, ObserveRequest, SceneState, SceneUpdate

if TYPE_CHECKING:
    from aiagentproject.vision.scene import VisualScene

ENV_CHECKPOINT = "AIAGENT_VISION_CHECKPOINT"
ENV_DEVICE = "AIAGENT_VISION_DEVICE"
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parents[4]
DEFAULT_CHECKPOINT = DEFAULT_CHECKPOINT_DIR / "course-final.pt"

_SINGLE_GEOMETRY_MAP = {
    "2x5_dense": "box_2x5_dense_src50",
    "2x5_wide": "box_2x5_wide_src54",
    "2x10_dense": "box_2x10_dense_src54_std",
    "2x10_wide": "box_2x10_wide_src54",
    "rotated": "box_2x5_rotated_src54",
}


def _wide_target_slots(slots: tuple[tuple[float, ...], ...]) -> tuple[tuple[float, ...], ...]:
    rows = sorted({y for _, y in slots})
    mid = (len(rows) - 1) / 2
    row_y = {y: (index - mid) * 0.012 for index, y in enumerate(rows)}
    return tuple((x, row_y[y]) for x, y in slots)


def _with_shifted_source(base: SimConfig, source_template: SimConfig) -> SimConfig:
    shift_x = -0.016
    src = source_template.cookie_transfer
    scene = replace(
        base.cookie_transfer,
        source_bin_center_m=(src.source_bin_center_m[0] + shift_x, src.source_bin_center_m[1]),
        cookie_source_positions_m=tuple(
            (x + shift_x, y) for x, y in src.cookie_source_positions_m
        ),
    )
    return replace(base, cookie_transfer=scene)


@cache
def course_geometries() -> dict[str, SimConfig]:
    """构建课程公开的 8 种静态几何配置，不读取任务 ID。"""
    configs = resource_root() / "configs"
    box_2x5_dense_src50 = load_config(configs / "cookie_batch.yaml")
    box_2x10_dense_src54_std = load_config(configs / "cookie_2x10.yaml")

    box_2x5_dense_src54 = _with_shifted_source(box_2x5_dense_src50, box_2x10_dense_src54_std)
    s54 = box_2x5_dense_src54.cookie_transfer
    box_2x5_wide_src54 = replace(
        box_2x5_dense_src54,
        cookie_transfer=replace(
            s54,
            target_bin_half_size_m=(s54.target_bin_half_size_m[0], 0.040),
            target_slots_local_m=_wide_target_slots(s54.target_slots_local_m),
        ),
    )
    tx, ty, tz = s54.target_bin_world_position_m
    box_2x5_rotated_src54 = replace(
        box_2x5_dense_src54,
        cookie_transfer=replace(s54, target_bin_world_position_m=(tx - 0.09, ty, tz)),
    )
    box_2x5_dual_src54 = replace(
        box_2x5_dense_src54,
        cookie_transfer=replace(
            s54,
            target_bin_world_position_m=(tx, ty + 0.04, tz),
            spare_target_bin_world_position_m=(tx - 0.025, ty - 0.055, tz),
        ),
    )

    box_2x10_dense_src54_shifted = _with_shifted_source(
        box_2x10_dense_src54_std, box_2x10_dense_src54_std
    )
    s210 = box_2x10_dense_src54_shifted.cookie_transfer
    box_2x10_wide_src54 = replace(
        box_2x10_dense_src54_shifted,
        cookie_transfer=replace(
            s210,
            target_bin_half_size_m=(s210.target_bin_half_size_m[0], 0.070),
            target_slots_local_m=_wide_target_slots(s210.target_slots_local_m),
        ),
    )
    return {
        "box_2x5_dense_src50": box_2x5_dense_src50,
        "box_2x5_dense_src54": box_2x5_dense_src54,
        "box_2x5_wide_src54": box_2x5_wide_src54,
        "box_2x5_rotated_src54": box_2x5_rotated_src54,
        "box_2x5_dual_src54": box_2x5_dual_src54,
        "box_2x10_dense_src54_std": box_2x10_dense_src54_std,
        "box_2x10_dense_src54_shifted": box_2x10_dense_src54_shifted,
        "box_2x10_wide_src54": box_2x10_wide_src54,
    }


@cache
def _layout_templates() -> dict[str, tuple[Any, ...]]:
    geoms = course_geometries()
    return {
        **{name: templates(geoms[key]) for name, key in _SINGLE_GEOMETRY_MAP.items()},
        "dual": templates(geoms["box_2x5_dual_src54"]),
    }


def detect_public_layout(observation: Observation) -> tuple[SimConfig, str]:
    """仅用开局公开图像与末端位姿判别公开几何和标定模式。"""
    front_img = observation.get(FRONT_IMAGE)
    if front_img is None or np.ptp(front_img) == 0:
        raise ValueError("视觉 SceneState 需要开启公开相机渲染")
    wrist_img = observation[LEFT_WRIST_IMAGE]
    eef = np.asarray(observation[EEF_POSE][:7], dtype=float)

    geoms = course_geometries()
    tpls = _layout_templates()
    front_cam = camera("front")

    single_scores = {
        name: locate_rim(front_img, front_cam, tpls[name][1]).score
        for name in _SINGLE_GEOMETRY_MAP
    }
    best_single = max(_SINGLE_GEOMETRY_MAP, key=lambda name: single_scores[name])

    m1 = locate_rim(front_img, front_cam, tpls["dual"][1])
    m2 = locate_rim(front_img, front_cam, tpls["dual"][2])
    sep = float(np.linalg.norm(m1.xy - m2.xy))
    min_dual = min(m1.score, m2.score)
    mean_dual = 0.5 * (m1.score + m2.score)
    target_kind = (
        "dual"
        if sep >= 0.078 and min_dual >= 0.50 and mean_dual >= single_scores[best_single] - 0.15
        else best_single
    )

    if target_kind == "dual":
        return geoms["box_2x5_dual_src54"], "basic"
    if target_kind == "rotated":
        return geoms["box_2x5_rotated_src54"], "basic"

    src_tpl = tpls["2x5_dense"][0]
    fs = locate_rim(front_img, front_cam, src_tpl)
    wrist_nom_cam = wrist_camera(eef, np.zeros(7))
    ws = locate_rim(wrist_img, wrist_nom_cam, src_tpl)
    fw_mm = float(np.linalg.norm(fs.xy - ws.xy) * 1000.0) if ws.score >= 0.20 else 0.0

    fit = calibrate_wrist(wrist_img, eef)
    w_delta = float(np.linalg.norm(fit - _NOMINAL_PAD_FIT)) if fit.any() else 0.0
    perturbed = (w_delta >= 0.28) or (fw_mm >= 3.5)
    profile = "calibrated" if perturbed else "basic"

    if target_kind == "2x5_wide":
        return geoms["box_2x5_wide_src54"], profile
    if target_kind == "2x10_wide":
        return geoms["box_2x10_wide_src54"], profile

    ref_xy = ws.xy if ws.score >= 0.20 else fs.xy
    if target_kind == "2x10_dense":
        key = "box_2x10_dense_src54_std" if (perturbed or float(ref_xy[0]) >= 0.163) else (
            "box_2x10_dense_src54_shifted"
        )
        return geoms[key], profile

    # 区分标准 2x5（列距 50.4 mm，中心 x≈0.175）与扩展 2x5（列距 54.4 mm，中心 x≈0.155）。
    top_z = 0.753 + 0.003 + 2 * 0.0125
    patch = plane(wrist_img, wrist_nom_cam, ref_xy, top_z, (115, 90), 0.001)
    xs = np.arange(-115, 116)
    outer54 = float(colored(patch)[:, (np.abs(xs) >= 101) & (np.abs(xs) <= 107)].mean())
    if not perturbed and outer54 >= 0.08:
        key = "box_2x5_dense_src54"
    elif perturbed or float(ref_xy[0]) >= 0.165:
        key = "box_2x5_dense_src50"
    else:
        key = "box_2x5_dense_src54"
    return geoms[key], profile


def resolve_checkpoint(checkpoint: str | Path | None = None) -> Path:
    """按参数、环境变量、仓库默认路径的优先级解析权重。"""
    raw = checkpoint if checkpoint is not None else os.environ.get(ENV_CHECKPOINT)
    path = Path(raw).expanduser() if raw else DEFAULT_CHECKPOINT
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到全视觉模型权重 {path}；可通过参数 checkpoint 或环境变量 {ENV_CHECKPOINT} 指定"
        )
    return path


def resolve_device(device: str | None = None) -> str:
    """按参数 > 环境变量 > auto（CUDA 优先否则 CPU）解析推理设备。"""
    raw = device if device is not None else os.environ.get(ENV_DEVICE)
    text = raw.strip() if raw is not None else ""
    if not text or text.lower() == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return text


class CourseVisualProvider:
    """课程全视觉 SceneProvider：复用单个 VisualScene 权重实例并每回合自动判定公开布局。"""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        device: str | None = None,
        config: SimConfig | None = None,
        profile: str | None = None,
    ) -> None:
        from aiagentproject.vision.scene import VisualScene

        self.checkpoint = resolve_checkpoint(checkpoint)
        self.device = resolve_device(device)
        self._fixed_config = config
        self._fixed_profile = profile
        init_config = config if config is not None else course_geometries()["box_2x5_dense_src50"]
        init_profile = profile if profile is not None else "basic"
        self.visual: VisualScene = VisualScene(
            init_config, init_profile, self.checkpoint, device=self.device
        )
        self._episode_configured = False

    def reset(self) -> None:
        self._episode_configured = False
        self.visual.reset()

    def _configure_episode(self, observation: Observation) -> None:
        if self._fixed_config is None or self._fixed_profile is None:
            detected_config, detected_profile = detect_public_layout(observation)
            self.visual.config = (
                self._fixed_config if self._fixed_config is not None else detected_config
            )
            self.visual.profile = (
                self._fixed_profile if self._fixed_profile is not None else detected_profile
            )
        self.visual.reset()
        self._episode_configured = True

    def predict(self, observation: Observation) -> SceneState:
        if not self._episode_configured:
            self._configure_episode(observation)
        return self.visual.predict(observation)

    def observe(self, observation: Observation, request: ObserveRequest) -> SceneUpdate:
        if not self._episode_configured:
            self._configure_episode(observation)
        return self.visual.observe(observation, request)
