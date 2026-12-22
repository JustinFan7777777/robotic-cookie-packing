"""将仿真几何和库存映射为状态机快照。"""

from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import linear_sum_assignment

from .policy import StateMachinePolicy
from .scene_state import (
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
    classify_tilt,
)

if TYPE_CHECKING:
    from a3_dual_arm_sim.tasks.cookie_transfer import A3CookieTransferEnv


def _body_pose(env: "A3CookieTransferEnv", body: int) -> Pose:
    return Pose(env.data.xpos[body].copy(), env.data.xmat[body].reshape(3, 3).copy())


def _tilt(rotation: np.ndarray) -> float:
    return float(np.arccos(np.clip(abs(rotation[2, 2]), 0, 1)))


def _source_box(env: "A3CookieTransferEnv", cookies: tuple[Pose, ...]) -> SourceBox:
    nominal = np.asarray(env.SOURCE_POSITIONS)
    slots = []
    for column, x in enumerate(np.unique(nominal[:, 0])):
        indices = np.flatnonzero(nominal[:, 0] == x)
        for row, index in enumerate(indices[np.argsort(nominal[indices, 1])]):
            pose = cookies[index] if env.privileged_cookie_in_source(index) else None
            tilt = _tilt(pose.rotation) if pose is not None else None
            slots.append(
                SourceSlot(
                    (column, row),
                    nominal[index] - env.SOURCE_CENTER,
                    Presence.OCCUPIED if pose is not None else Presence.EMPTY,
                    pose,
                    tilt,
                    classify_tilt(tilt) if tilt is not None else TiltClass.UNKNOWN,
                )
            )
    return SourceBox(_body_pose(env, env._source_bin_body), tuple(slots))


def _match_target_slots(
    xy: np.ndarray,
    contained: list[tuple[np.ndarray, bool]],
) -> dict[int, bool]:
    if not contained:
        return {}
    centers = np.stack([center for center, _ in contained])
    columns, slot_columns = np.unique(xy[:, 0], return_inverse=True)
    cookie_columns = np.abs(centers[:, 0, None] - columns).argmin(axis=1)
    # 已通过盒内几何检查。列内保留最多的一一匹配，再按槽距选行。
    assigned = {}
    for column in range(len(columns)):
        cookies = np.flatnonzero(cookie_columns == column)
        slots = np.flatnonzero(slot_columns == column)
        distances = np.linalg.norm(centers[cookies, None] - xy[slots], axis=2)
        rows, indices = linear_sum_assignment(distances)
        assigned.update(
            (int(slots[index]), contained[cookies[row]][1])
            for row, index in zip(rows, indices, strict=True)
        )
    return assigned


def _target_box(
    env: "A3CookieTransferEnv",
    body: int,
    key: int,
    quota: int,
    geometry: SceneGeometry,
    cookies: tuple[Pose, ...],
) -> TargetBox:
    pose = _body_pose(env, body)
    xy = np.asarray(env.TARGET_SLOTS_LOCAL)
    rows = len(xy) // 2
    limit = env.CONTACT_CONTAINMENT_TOLERANCE_M
    contained = []
    for cookie in cookies:
        center = pose.rotation.T @ (cookie.position_m - pose.position_m)
        rotation = pose.rotation.T @ cookie.rotation
        extent = np.abs(rotation) @ geometry.cookie_half_size_m
        bottom = center[2] - extent[2]
        # 盒内几何条件来自 tasks/cookie_scenarios.py 的 _inside_bin_region。
        if (
            np.all(np.abs(center[:2]) + extent[:2] <= env.TARGET_INNER_HALF_SIZE + limit)
            and geometry.target_floor_local_z_m - 0.003 <= bottom < env.TARGET_WALL_HEIGHT + limit
        ):
            upright = classify_tilt(_tilt(rotation)) != TiltClass.EXCLUDED
            contained.append((center[:2], upright))

    assigned = _match_target_slots(xy, contained)
    slots = tuple(
        TargetSlot(
            (index % 2, index // 2),
            point.copy(),
            Presence.OCCUPIED if index in assigned else Presence.EMPTY,
            assigned.get(index),
        )
        for index, point in enumerate(xy)
    )
    return TargetBox(key, pose, rows, quota, slots)


def read_scene(env: "A3CookieTransferEnv") -> SceneState:
    config = env.config.cookie_transfer
    geometry = SceneGeometry(
        env.COOKIE_HALF_SIZE.copy(),
        env.SOURCE_FLOOR_TOP_Z,
        env.SOURCE_WALL_TOP_Z,
        config.target_floor_z_m + config.bin_wall_thickness_m / 2,
        env._target_cookie_center_z,
        config.source_bin_half_size_m,
        config.target_bin_half_size_m,
        config.target_bin_wall_height_m,
        config.bin_wall_thickness_m,
    )
    cookies = tuple(_body_pose(env, body) for body in env._cookie_bodies)
    bodies = [env._target_bin_body]
    spare_body = getattr(env, "_spare_body", None)
    if spare_body is not None:
        bodies.append(spare_body)
    quota = 5 if len(bodies) == 2 else len(env.TARGET_SLOTS_LOCAL)
    targets = tuple(
        _target_box(env, body, key, quota, geometry, cookies) for key, body in enumerate(bodies)
    )
    return SceneState(_source_box(env, cookies), targets, geometry)


class OracleScene:
    def __init__(self) -> None:
        self._env: A3CookieTransferEnv | None = None

    def bind_env(self, env: "A3CookieTransferEnv") -> None:
        self._env = env

    def reset(self) -> None:
        pass

    def observe(self, observation: Observation, request: ObserveRequest) -> SceneUpdate:
        if self._env is None:
            raise RuntimeError("请先通过 bind_env 绑定仿真环境")
        return SceneUpdate(read_scene(self._env))


class OraclePolicy(StateMachinePolicy):
    def __init__(self) -> None:
        self._oracle = OracleScene()
        super().__init__(self._oracle)

    def bind_env(self, env: "A3CookieTransferEnv") -> None:
        self._oracle.bind_env(env)

    def close(self) -> None:
        super().close()
        self._oracle._env = None


def make_oracle_policy() -> OraclePolicy:
    return OraclePolicy()
