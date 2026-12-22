"""只从公开图像、TCP、开度和触觉判断技能进度。"""

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from ..rgb_geometry import camera, colored, pixels
from .planner import BATCH_SIZE, BatchPlan
from .scene_state import Observation, Pose, TargetBox, Vector, slot_world
from .skills import CLOSED_JAW_GAP_M, HeldEstimate, RobotObservation


class LiftStatus(StrEnum):
    OK = "ok"
    EMPTY = "empty"
    WRONG_COUNT = "wrong_count"
    UNKNOWN = "unknown"


class WallCheck(StrEnum):
    CLEAR = "clear"
    WALL = "wall"


class ReleaseCheck(StrEnum):
    OK = "ok"
    STILL_HELD = "still_held"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CheckParams:
    # 触觉门限以旧 rgb_batch.py 的空抓、释放和碰壁规则为初值。
    empty_touch_n: float = 0.12
    empty_opening: float = 0.32
    grip_touch_n: float = 0.5
    single_grip_touch_n: float = 0.35
    release_touch_n: float = 0.5
    wall_touch_n: float = 20.0
    wall_samples: int = 3
    lift_samples: int = 3
    release_samples: int = 6
    verify_budget: int = 36
    # configs/cookie_batch.yaml 的五块标称厚度与公开指垫尺寸。
    compressed_pitch_m: float = 0.006333
    closed_jaw_gap_m: float = CLOSED_JAW_GAP_M
    jaw_travel_m: float = 0.085
    count_tolerance: float = 0.35
    target_cookie_top_local_z_m: float = 0.03375


@dataclass
class CheckHistory:
    robots: deque[RobotObservation] = field(default_factory=lambda: deque(maxlen=12))

    def add(self, robot: RobotObservation) -> None:
        self.robots.append(robot)

    def reset(self) -> None:
        self.robots.clear()


@dataclass(frozen=True)
class LiftCheck:
    status: LiftStatus
    held: HeldEstimate = field(default_factory=HeldEstimate)


def check_lift(
    observation: Observation, history: CheckHistory, batch: BatchPlan, params: CheckParams
) -> LiftCheck:
    readings = list(history.robots)[-params.lift_samples :]
    if len(readings) < params.lift_samples:
        return LiftCheck(LiftStatus.UNKNOWN)
    expected = len(batch.source_slots)
    opening_delta = (expected - BATCH_SIZE) * params.compressed_pitch_m / params.jaw_travel_m
    empty_opening = max(0.04, params.empty_opening + opening_delta)
    if all(r.touch.max() < params.empty_touch_n and r.opening < empty_opening for r in readings):
        return LiftCheck(LiftStatus.EMPTY, HeldEstimate(0, confident=True))
    grip_touch = params.single_grip_touch_n if expected == 1 else params.grip_touch_n
    if not all(r.touch.min() >= grip_touch for r in readings):
        return LiftCheck(LiftStatus.UNKNOWN)

    opening = np.median([r.opening for r in readings])
    width = params.closed_jaw_gap_m + opening * params.jaw_travel_m
    estimate = width / params.compressed_pitch_m
    count = round(estimate)
    if abs(estimate - count) > params.count_tolerance:
        return LiftCheck(LiftStatus.UNKNOWN)
    held = HeldEstimate(count, confident=True)
    if count == expected:
        return LiftCheck(LiftStatus.OK, held)
    return LiftCheck(LiftStatus.WRONG_COUNT, held)


def check_wall(
    observation: Observation, history: CheckHistory, goal: Pose, params: CheckParams
) -> WallCheck:
    readings = list(history.robots)[-params.wall_samples :]
    if len(readings) == params.wall_samples and all(
        r.touch.max() > params.wall_touch_n for r in readings
    ):
        return WallCheck.WALL
    return WallCheck.CLEAR


def lower_stall_shift(
    history: CheckHistory, goal: Pose, across: Vector, up: Vector
) -> Vector | None:
    """下降在盒底附近停滞时，只沿盒体列轴校正，保留前后批的行距。"""
    readings = list(history.robots)[-8:]
    if len(readings) < 8:
        return None
    positions = np.stack([reading.tcp for reading in readings])
    if np.linalg.norm(np.ptp(positions, axis=0)) >= 0.0005:
        return None
    offset = positions[-1] - goal.position_m
    height = float(offset @ up)
    across_error = float(offset @ across)
    if abs(height) <= 0.003 and 0.0025 < abs(across_error) <= 0.008:
        return across * across_error
    return None


def check_release(
    observation: Observation,
    history: CheckHistory,
    box: TargetBox,
    batch: BatchPlan,
    params: CheckParams,
) -> ReleaseCheck:
    readings = list(history.robots)[-params.release_samples :]
    if len(readings) < params.release_samples:
        return ReleaseCheck.UNKNOWN
    grip_touch = params.single_grip_touch_n if len(batch.source_slots) == 1 else params.grip_touch_n
    if all(r.touch.min() >= grip_touch for r in readings):
        return ReleaseCheck.STILL_HELD
    if not all(r.touch.max() < params.release_touch_n for r in readings):
        return ReleaseCheck.UNKNOWN

    wrist = observation.get("observation.images.left_wrist")
    if wrist is None or wrist.ndim != 3 or wrist.shape[2] != 3:
        return ReleaseCheck.UNKNOWN
    robot = readings[-1]
    points = np.stack(
        [slot_world(box, key, params.target_cookie_top_local_z_m) for key in batch.target_slots]
    )
    # 多个横向采样点减少盒沿、指垫和单像素颜色误差。
    points = (
        points[:, None, :] + np.linspace(-0.012, 0.012, 7)[None, :, None] * box.pose.rotation[:, 0]
    )
    uv = np.rint(pixels(points, camera("left", np.r_[robot.tcp, robot.quaternion]), wrist.shape))
    u, v = uv.astype(int).transpose(2, 0, 1)
    h, w = wrist.shape[:2]
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not inside.all():
        return ReleaseCheck.UNKNOWN
    if np.all(colored(wrist)[v, u].sum(axis=1) >= 4):
        return ReleaseCheck.OK
    return ReleaseCheck.UNKNOWN
