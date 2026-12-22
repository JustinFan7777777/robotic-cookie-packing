"""从公开观测建立状态机使用的多盒视觉快照。"""

import numpy as np
import torch
from a3_dual_arm_sim.contracts import FRONT_IMAGE

from aiagentproject.state_machine.scene_state import (
    Observation,
    ObserveRequest,
    Pose,
    Presence,
    SceneGeometry,
    SceneState,
    SceneUpdate,
    SourceBox,
    SourceSlot,
    TargetBox,
    TargetSlot,
    TiltClass,
)

from .estimators import (
    calibrate_episode,
    estimate_matches,
    public_views,
    source_grid,
    target_base_z,
    target_grid,
)
from .slot_cnn import SOURCE_PREDICTIONS, load_predictor, predict_labels_and_target_probs


def _pose(match, z):
    c, s = np.cos(match.yaw), np.sin(match.yaw)
    return Pose(np.array([*match.xy, z]), np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))


def assemble_scene(config, matches, labels):
    """按公开几何生成槽号和名义饼干抓取位姿。"""
    geometry = config.cookie_transfer
    source_floor = geometry.source_floor_z_m + geometry.bin_wall_thickness_m / 2
    target_floor = geometry.target_floor_z_m + geometry.bin_wall_thickness_m / 2
    half_size = np.asarray(geometry.cookie_half_size_m, dtype=float)
    scene_geometry = SceneGeometry(
        half_size,
        source_floor,
        geometry.source_wall_base_z_m + geometry.source_bin_wall_height_m,
        target_floor,
        target_floor + half_size[2],
    )
    source_pose = _pose(matches[0], 0.0)
    source_slots = []
    targets = []
    source_layout = source_grid(geometry)
    target_layout = target_grid(geometry)
    if len(labels) != len(source_layout) + (len(matches) - 1) * len(target_layout):
        raise ValueError("CNN 输出数量与场景的公开槽布局不一致")
    for (key, xy), label in zip(source_layout.items(), labels[: len(source_layout)], strict=True):
        present, tilt = SOURCE_PREDICTIONS[label]
        cookie = None
        if tilt == TiltClass.UPRIGHT:
            center = source_pose.position_m + source_pose.rotation @ np.r_[xy, 0.0]
            center[2] = source_floor + half_size[2]
            cookie = Pose(center, source_pose.rotation)
        source_slots.append(SourceSlot(key, xy, present, cookie_pose=cookie, tilt_class=tilt))

    offset = len(source_layout)
    quota = 5 if len(matches) == 3 else len(target_layout)
    for key, match in enumerate(matches[1:]):
        slots = []
        for slot_key, xy in target_layout.items():
            occupied = labels[offset] == 4
            occupancy = Presence.OCCUPIED if occupied else Presence.EMPTY
            # 与状态机的视觉字段约定一致，占用槽计为完成放置。
            slots.append(
                TargetSlot(slot_key, np.asarray(xy), occupancy, True if occupied else None)
            )
            offset += 1
        targets.append(
            TargetBox(
                key,
                _pose(match, target_base_z(geometry)),
                len(target_layout) // 2,
                quota,
                tuple(slots),
            )
        )
    return SceneState(SourceBox(source_pose, tuple(source_slots)), tuple(targets), scene_geometry)


class VisualScene:
    """每回合在第一帧标定，后续用工位和槽位预测返回完整快照。"""

    def __init__(self, config, profile: str, checkpoint, *, device="cpu"):
        self.config = config
        self.profile = profile
        self.device = torch.device(device)
        self.net, self.exclusion = load_predictor(checkpoint, self.device)
        self.calibration = None
        self.last_target_probs: dict[tuple[int, tuple[int, int]], float] = {}

    def reset(self) -> None:
        self.calibration = None
        self.last_target_probs = {}

    def predict(self, observation: Observation) -> SceneState:
        front = observation[FRONT_IMAGE]
        if np.ptp(front) == 0:
            raise ValueError("视觉 SceneState 需要开启公开相机渲染")
        if self.calibration is None:
            self.calibration = calibrate_episode(observation, self.config, self.profile)
        views = public_views(observation, self.calibration)
        matches = estimate_matches(views, self.config, self.calibration)
        labels, target_probs = predict_labels_and_target_probs(
            self.net, views, matches, self.config.cookie_transfer, self.device, self.exclusion
        )
        scene = assemble_scene(self.config, matches, labels)
        slot_keys = [(box.key, slot.key) for box in scene.targets for slot in box.slots]
        self.last_target_probs = dict(zip(slot_keys, target_probs, strict=True))
        return scene

    def observe(self, observation: Observation, request: ObserveRequest) -> SceneUpdate:
        return SceneUpdate(self.predict(observation))
