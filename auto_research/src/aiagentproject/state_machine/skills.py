"""用公开 TCP、速度和夹爪读数执行已规划的批量搬运。"""

from dataclasses import dataclass, replace
from enum import StrEnum

import mujoco
import numpy as np

from ..vision.refine import refine_source_column, refine_target_slot
from .planner import BATCH_SIZE, BatchPlan
from .scene_state import Observation, ObserveRequest, Pose, Presence, SceneState, Vector, slot_world

# sim/actions.py 的动作尺度，controllers/cookie_expert.py 的直立工具坐标系。
DELTA_POSITION_M = 0.025
DELTA_ROTATION_RAD = 0.10
CANONICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
CLOSED_JAW_GAP_M = 0.00536


@dataclass(frozen=True)
class RobotObservation:
    tcp: Vector
    quaternion: Vector
    speed: float
    opening: float
    touch: Vector

    @classmethod
    def from_observation(cls, observation: Observation) -> "RobotObservation":
        eef = np.asarray(observation["observation.eef_pose"], dtype=np.float64)
        state = np.asarray(observation["observation.state"], dtype=np.float64)
        velocity = np.asarray(observation["observation.velocity"], dtype=np.float64)
        force = np.asarray(observation["observation.force"], dtype=np.float64)
        if (
            any(
                vector.shape != (length,) or not np.isfinite(vector).all()
                for vector, length in ((eef, 14), (state, 16), (velocity, 16), (force, 18))
            )
            or np.linalg.norm(eef[3:7]) < 1e-6
        ):
            raise ValueError("公开机器人观测的形状或数值无效")
        return cls(eef[:3], eef[3:7], float(np.linalg.norm(velocity[:7])), state[7], force[12:14])

    def pose(self) -> Pose:
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self.quaternion)
        return Pose(self.tcp, rotation.reshape(3, 3))


@dataclass(frozen=True)
class SkillParams:
    # 默认值见设计第 4 节及 same_column_batch_expert.py 对应阶段。
    # 标准腕姿的局部 -Y 朝上，指垫中心比 TCP 高 14.676 mm。
    pad_offset_tool_m: tuple[float, float, float] = (0.0, -0.014676, 0.0)
    source_clearance_m: float = 0.082
    pinch_height_m: float = 0.010
    target_clearance_m: float = 0.060
    target_lift_m: float = 0.002
    # 第一列靠外留出第二批的空间，第二列给外壁保留插入余量。
    target_column_bias_m: tuple[float, float] = (0.0025, 0.0015)
    target_neighbor_clearance_m: float = 0.002
    tight_neighbor_clearance_m: float = 0.004
    tight_release_gap_m: float = 0.003
    column_pitch_deg: tuple[int, ...] = (0, -15, -35, -35)
    jaw_travel_m: float = 0.085
    insertion_overlap_m: float = 0.0038
    min_opening: float = 0.28
    followup_opening: float = 0.33
    release_opening: float = 0.49
    narrow_release_opening: float = 0.18
    grip_force_n: float = 1.3
    stable_grip_force_n: float = 1.0
    single_grip_force_n: float = 0.45
    single_stable_grip_force_n: float = 0.35
    approach_speed: float = 0.015
    preclose_speed: float = 0.001
    descend_speed: tuple[float, float] = (0.0035, 0.001)
    close_speed: float = 0.0008
    lift_speed: tuple[float, float] = (0.0035, 0.0018)
    move_speed: float = 0.005
    lower_speed: tuple[float, float] = (0.003, 0.0012)
    open_speed: float = 0.001
    retract_speed: float = 0.005
    near_m: float = 0.015
    phase_limit: int = 420
    scan_clearance_m: float = 0.11


@dataclass(frozen=True)
class HeldEstimate:
    count: int | None = None
    offset_world_m: Vector | None = None
    confident: bool = False


@dataclass(frozen=True)
class Waypoints:
    pick: Pose
    source_high: Pose
    target_high: Pose
    place: Pose
    insert_opening: float
    min_opening: float
    followup_opening: float
    release_opening: float
    grip_force_n: float
    stable_grip_force_n: float


def _pitch(angle_deg: float) -> Vector:
    c, s = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def build_waypoints(scene: SceneState, batch: BatchPlan, params: SkillParams) -> Waypoints:
    slots = {slot.key: slot for slot in scene.source.slots}
    poses = [slots[key].cookie_pose for key in batch.source_slots]
    if any(pose is None for pose in poses):
        raise ValueError("抓取路点需要已知的饼干位姿")
    positions = np.stack([pose.position_m for pose in poses])
    rotations = np.stack([pose.rotation for pose in poses])
    column = batch.source_slots[0][0]
    last_column = len(params.column_pitch_deg) - 1
    pitch = params.column_pitch_deg[min(column, last_column)]
    if column == last_column and scene.source.pose.position_m[0] >= 0.185:
        pitch = -40
    pick_rotation = scene.source.pose.rotation @ _pitch(pitch) @ CANONICAL
    jaw = pick_rotation[:, 0]
    projected = positions @ jaw
    extent = np.abs(rotations.transpose(0, 2, 1) @ jaw) @ scene.geometry.cookie_half_size_m
    low, high = float(np.min(projected - extent)), float(np.max(projected + extent))
    center = positions.mean(axis=0)
    center += ((low + high) / 2 - center @ jaw) * jaw
    pick = center + [0.0, 0.0, params.pinch_height_m] - pick_rotation @ params.pad_offset_tool_m
    insert = float(np.clip((high - low - params.insertion_overlap_m) / params.jaw_travel_m, 0, 1))
    count = len(batch.source_slots)
    pitch_m = 2 * scene.geometry.cookie_half_size_m[1]
    opening_delta = (count - BATCH_SIZE) * pitch_m / params.jaw_travel_m

    box = next(box for box in scene.targets if box.key == batch.target_key)
    z = scene.geometry.target_cookie_center_local_z_m + params.target_lift_m
    target_center = np.mean([slot_world(box, key, z) for key in batch.target_slots], axis=0)
    target_col, first_row = batch.target_slots[0]
    last_row = batch.target_slots[-1][1]
    target_center += box.pose.rotation[:, 0] * params.target_column_bias_m[target_col]
    column_slots = {slot.key[1]: slot for slot in box.slots if slot.key[0] == target_col}
    neighbors = [
        (side, column_slots[row], column_slots[row + side])
        for row, side in ((first_row, -1), (last_row, 1))
        if row + side in column_slots and column_slots[row + side].occupancy == Presence.OCCUPIED
    ]
    tight = count < BATCH_SIZE and any(
        abs(slot.local_xy_m[1] - neighbor.local_xy_m[1]) < 1.5 * pitch_m
        for _, slot, neighbor in neighbors
    )
    clearance = params.tight_neighbor_clearance_m if tight else params.target_neighbor_clearance_m
    target_center -= box.pose.rotation[:, 1] * clearance * sum(side for side, _, _ in neighbors)
    release_opening = max(params.narrow_release_opening, params.release_opening + opening_delta)
    if tight:
        # 贴着预填块释放时，手指只张开到能脱离夹持，再以同样开度向上撤回。
        release_width_m = count * pitch_m + params.tight_release_gap_m
        release_opening = min(
            release_opening, (release_width_m - CLOSED_JAW_GAP_M) / params.jaw_travel_m
        )
    # 夹中后以抓前的相对姿态为初值，将抓取腕俯仰与饼干倾度一起补偿。
    cookie_in_tool = pick_rotation.T @ rotations[len(rotations) // 2]
    place_rotation = (
        box.pose.rotation @ _pitch(8 if column == last_column else 0) @ cookie_in_tool.T
    )
    place = target_center - place_rotation @ (pick_rotation.T @ (center - pick))
    return Waypoints(
        Pose(pick, pick_rotation),
        Pose(pick + [0.0, 0.0, params.source_clearance_m], pick_rotation),
        Pose(place + box.pose.rotation[:, 2] * params.target_clearance_m, place_rotation),
        Pose(place, place_rotation),
        insert,
        max(0.0, params.min_opening + opening_delta),
        max(0.0, params.followup_opening + opening_delta),
        release_opening,
        params.single_grip_force_n if count == 1 else params.grip_force_n,
        params.single_stable_grip_force_n if count == 1 else params.stable_grip_force_n,
    )


def scan_waypoint(request: ObserveRequest, pose: Pose, params: SkillParams) -> Pose:
    return Pose(pose.position_m + [0.0, 0.0, params.scan_clearance_m], pose.rotation @ CANONICAL)


def align_pick(
    observation: Observation,
    scene: SceneState,
    batch: BatchPlan,
    waypoints: Waypoints,
    wrist_calibration: Vector | None,
) -> Waypoints:
    geometry = scene.geometry
    source = scene.source.pose
    rim = Pose(np.r_[source.position_m[:2], geometry.source_wall_top_z_m], source.rotation)
    slots = {slot.key: slot for slot in scene.source.slots}
    cookies = [slots[key].cookie_pose for key in batch.source_slots]
    tops = np.stack(
        [pose.position_m + pose.rotation[:, 2] * geometry.cookie_half_size_m[2] for pose in cookies]
    )
    shift = refine_source_column(
        observation,
        rim,
        tops,
        geometry.source_rim_half_size_m,
        geometry.wall_thickness_m,
        wrist_calibration=wrist_calibration,
    )
    return replace(
        waypoints,
        pick=replace(waypoints.pick, position_m=waypoints.pick.position_m + shift),
        source_high=replace(
            waypoints.source_high, position_m=waypoints.source_high.position_m + shift
        ),
    )


def align_place(
    observation: Observation,
    scene: SceneState,
    batch: BatchPlan,
    waypoints: Waypoints,
    wrist_calibration: Vector | None,
) -> Waypoints:
    geometry = scene.geometry
    box = next(box for box in scene.targets if box.key == batch.target_key)
    half_size = geometry.target_rim_half_size_m
    if half_size is None:
        # 只给出名义槽布局的视觉快照也按课程盒规格工作。
        wide = max(abs(slot.local_xy_m[1]) for slot in box.slots) > (box.rows - 1) * 0.0045
        half_y = (0.070 if wide else 0.0508333333) if box.rows == 10 else (0.040 if wide else 0.035)
        half_size = (0.063, half_y)
    rim = Pose(
        box.pose.position_m + box.pose.rotation[:, 2] * geometry.target_wall_height_m,
        box.pose.rotation,
    )
    slot_x = next(slot.local_xy_m[0] for slot in box.slots if slot.key == batch.target_slots[0])
    shift = refine_target_slot(
        observation,
        rim,
        half_size,
        geometry.wall_thickness_m,
        wrist_calibration=wrist_calibration,
        slot_x_m=slot_x,
    )
    return replace(
        waypoints,
        place=replace(waypoints.place, position_m=waypoints.place.position_m + shift),
        target_high=replace(
            waypoints.target_high, position_m=waypoints.target_high.position_m + shift
        ),
    )


def hold(opening: float) -> Vector:
    action = np.zeros(14)
    action[6] = np.clip(opening, 0, 1) * 2 - 1
    action[13] = 1.0
    return action


def servo(
    robot: RobotObservation, goal: Pose, opening: float, speed_m_per_step: float
) -> tuple[Vector, bool]:
    # batch_expert.py 的减速和到位门限，反馈改用公开 TCP。
    error = goal.position_m - robot.tcp
    distance = np.linalg.norm(error)
    speed = speed_m_per_step
    if distance < 0.020 and speed > 0.002:
        speed = max(0.0012, speed * distance / 0.020)
    action = hold(opening)
    action[:3] = error * min(1.0, speed / max(distance, 1e-9)) / DELTA_POSITION_M
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(goal.rotation.ravel()))
    angle = np.empty(3)
    mujoco.mju_subQuat(angle, quat, robot.quaternion)
    magnitude = np.linalg.norm(angle)
    action[3:6] = angle * min(1.0, 0.05 / max(magnitude, 1e-9)) / DELTA_ROTATION_RAD
    reached = distance < 0.0025 and magnitude < 0.045 and robot.speed < 0.25
    return np.clip(action, -1, 1), bool(reached)


class Phase(StrEnum):
    APPROACH = "approach"
    PRE_CLOSE = "pre_close"
    DESCEND = "descend"
    CLOSE = "close"
    LIFT = "lift"
    MOVE_TO_SLOT = "move_to_slot"
    LOWER = "lower"
    OPEN = "open"
    RETRACT = "retract"


@dataclass(frozen=True)
class SkillState:
    phase: Phase
    opening: float
    age: int = 0
    stable: int = 0
    followup: bool = False


@dataclass(frozen=True)
class SkillStep:
    action: Vector
    state: SkillState
    reached: bool
    timed_out: bool


def placement_goal(goal: Pose, held: HeldEstimate) -> Pose:
    if held.offset_world_m is None:
        return goal
    return replace(goal, position_m=goal.position_m - held.offset_world_m)


def step_skill(
    state: SkillState,
    robot: RobotObservation,
    waypoints: Waypoints,
    held: HeldEstimate,
    params: SkillParams,
) -> SkillStep:
    opening, phase = state.opening, state.phase
    age, stable = state.age + 1, state.stable
    touch = float(robot.touch.min())
    if phase == Phase.APPROACH:
        goal, speed, opening = waypoints.source_high, params.approach_speed, 1.0
    elif phase == Phase.PRE_CLOSE:
        goal, speed, opening = (
            waypoints.source_high,
            params.preclose_speed,
            waypoints.insert_opening,
        )
        stable = stable + 1 if abs(robot.opening - opening) <= 0.008 else 0
    elif phase == Phase.DESCEND:
        goal = waypoints.pick
        speed = params.descend_speed[
            int(np.linalg.norm(goal.position_m - robot.tcp) <= params.near_m)
        ]
    elif phase == Phase.CLOSE:
        goal, speed = waypoints.pick, params.close_speed
        if touch < waypoints.grip_force_n or (
            state.followup and opening > waypoints.followup_opening
        ):
            opening = max(waypoints.min_opening, opening - (0.006 if touch < 0.5 else 0.003))
        secure = touch >= waypoints.stable_grip_force_n and (
            not state.followup or opening <= waypoints.followup_opening
        )
        stable = stable + 1 if secure else 0
    elif phase == Phase.LIFT:
        goal = waypoints.source_high
        speed = params.lift_speed[int(robot.tcp[2] - waypoints.pick.position_m[2] < params.near_m)]
        if touch < waypoints.stable_grip_force_n:
            opening = max(waypoints.min_opening, opening - 0.001)
    elif phase == Phase.MOVE_TO_SLOT:
        goal, speed = placement_goal(waypoints.target_high, held), params.move_speed
    elif phase == Phase.LOWER:
        goal = placement_goal(waypoints.place, held)
        speed = params.lower_speed[
            int(np.linalg.norm(goal.position_m - robot.tcp) <= params.near_m)
        ]
    elif phase == Phase.OPEN:
        goal, speed = placement_goal(waypoints.place, held), params.open_speed
        opening = min(waypoints.release_opening, opening + 0.015)
    else:
        goal, speed = placement_goal(waypoints.target_high, held), params.retract_speed

    action, reached = servo(robot, goal, opening, speed)
    if phase == Phase.PRE_CLOSE:
        reached = stable >= 2
    elif phase == Phase.DESCEND:
        reached |= np.linalg.norm(goal.position_m - robot.tcp) < 0.004 and robot.touch.max() > 0.5
    elif phase == Phase.CLOSE:
        reached = stable >= 3 or (opening <= waypoints.min_opening and age >= 40)
    elif phase == Phase.OPEN:
        reached = age >= 8 and opening >= waypoints.release_opening
    limit = (
        min(120, params.phase_limit)
        if phase in (Phase.APPROACH, Phase.PRE_CLOSE)
        else params.phase_limit
    )
    return SkillStep(
        action,
        replace(state, opening=opening, age=age, stable=stable),
        bool(reached),
        not reached and age >= limit,
    )
