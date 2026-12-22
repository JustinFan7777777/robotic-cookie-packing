"""编排观察、批量搬运和公开检查。"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from ..vision.refine import estimate_wrist_calibration
from .checks import (
    CheckHistory,
    CheckParams,
    LiftStatus,
    ReleaseCheck,
    WallCheck,
    check_lift,
    check_release,
    check_wall,
    lower_stall_shift,
)
from .planner import BatchPlan, PlanStatus, next_batch
from .scene_state import Observation, ObserveRequest, ScanScope, SceneProvider, SlotKey, Vector
from .skills import (
    HeldEstimate,
    Phase,
    RobotObservation,
    SkillParams,
    SkillState,
    align_pick,
    align_place,
    build_waypoints,
    hold,
    placement_goal,
    scan_waypoint,
    servo,
    step_skill,
)

NEXT_PHASE = {
    Phase.APPROACH: Phase.PRE_CLOSE,
    Phase.PRE_CLOSE: Phase.DESCEND,
    Phase.DESCEND: Phase.CLOSE,
    Phase.CLOSE: Phase.LIFT,
    Phase.LIFT: "check_lift",
    Phase.MOVE_TO_SLOT: Phase.LOWER,
    Phase.LOWER: Phase.OPEN,
    Phase.OPEN: Phase.RETRACT,
    Phase.RETRACT: "check_release",
}


class StateMachinePolicy:
    action_mode = "cartesian_delta"
    requires_cameras = True

    def __init__(
        self,
        scene_provider: SceneProvider,
        params: SkillParams | None = None,
        checks: CheckParams | None = None,
    ) -> None:
        self.provider = scene_provider
        self.params = params if params is not None else SkillParams()
        self.checks = checks if checks is not None else CheckParams()
        self.history = CheckHistory()
        self.reset()

    def reset(self, context=None) -> None:
        self.provider.reset()
        self.opening = 1.0
        self.batch: BatchPlan | None = None
        self.last_source_column: int | None = None
        self.retry_counts: dict[BatchPlan, int] = {}
        self.skipped_source: set[tuple[SlotKey, ...]] = set()
        self.calibration_pending = True
        self.wrist_calibration: Vector | None = None
        self.wall_retries = 0
        self.rescans = 0
        self.scan_arrived = False
        self.request = ObserveRequest()
        self.held = HeldEstimate()
        self.scene = None
        self.failure = ""
        self.release_confirmed = False
        self._advance("observe")

    @property
    def phase_name(self) -> str:
        return f"{self.phase}:{self.failure}" if self.failure else str(self.phase)

    def close(self) -> None:
        self.reset()

    def _advance(self, phase: Phase | str) -> None:
        self.phase = phase
        self.age = 0
        self.history.reset()
        if isinstance(phase, Phase):
            followup = self.batch.source_slots[0][0] == self.last_source_column
            self.skill = SkillState(phase, self.opening, followup=followup)

    def _observe(self, observation: Observation, robot: RobotObservation) -> np.ndarray:
        update = self.provider.observe(
            observation, replace(self.request, scan_arrived=self.scan_arrived)
        )
        self.scan_arrived = False
        if update.scan_box_pose is not None:
            goal = scan_waypoint(self.request, update.scan_box_pose, self.params)
            action, self.scan_arrived = servo(robot, goal, self.opening, self.params.approach_speed)
            if self.age >= self.params.phase_limit:
                self.failure = self.failure or "check.scan_timeout"
                self._advance("hold")
            return action
        if update.scene is None:
            if self.age >= self.params.phase_limit:
                self.failure = self.failure or "check.scene_unavailable"
                self._advance("hold")
            return hold(self.opening)

        self.scene = update.scene
        plan = next_batch(self.scene, min_count=1, skip_source=self.skipped_source)
        if plan.status == PlanStatus.MOVE:
            self.batch = plan.batch
            self.waypoints = build_waypoints(self.scene, self.batch, self.params)
            self.wall_retries = 0
            self.rescans = 0
            self.held = HeldEstimate()
            self._advance(Phase.APPROACH)
        elif plan.status == PlanStatus.FULL:
            self._advance("full")
        else:
            self.failure = self.failure or f"decision.{plan.reason}"
            self.rescans += 1
            self._advance("rescan" if self.rescans < 4 else "hold")
        return hold(self.opening)

    def _recover(self, reason: str, *, return_load: bool = False) -> None:
        self.failure = reason
        self.retry_counts[self.batch] = self.retry_counts.get(self.batch, 0) + 1
        self._advance("return_high" if return_load else "retreat_source")

    def _skill_step(self, observation: Observation, robot: RobotObservation) -> np.ndarray:
        phase = self.phase
        if phase in (Phase.DESCEND, Phase.LOWER):
            goal = self.waypoints.pick if phase == Phase.DESCEND else self.waypoints.place
            if check_wall(observation, self.history, goal, self.checks) == WallCheck.WALL:
                if phase == Phase.DESCEND:
                    self._recover("check.source_wall")
                elif self.wall_retries == 0:
                    self.wall_retries += 1
                    self.failure = "check.target_wall"
                    self._advance("relieve")
                elif abs(goal.position_m[2] - robot.tcp[2]) < 0.009:
                    self.waypoints = replace(self.waypoints, place=robot.pose())
                    self._advance(Phase.OPEN)
                else:
                    self._recover("check.target_wall", return_load=True)
                return hold(self.opening)
            if phase == Phase.LOWER and self.wall_retries == 0 and self.age >= 60:
                box = next(box for box in self.scene.targets if box.key == self.batch.target_key)
                shift = lower_stall_shift(
                    self.history,
                    placement_goal(goal, self.held),
                    box.pose.rotation[:, 0],
                    box.pose.rotation[:, 2],
                )
                if shift is not None:
                    high = self.waypoints.target_high
                    self.waypoints = replace(
                        self.waypoints,
                        place=replace(goal, position_m=goal.position_m + shift),
                        target_high=replace(high, position_m=high.position_m + shift),
                    )
                    self.wall_retries += 1
                    self.failure = "check.lower_stalled"
                    self._advance("relieve")
                    return hold(self.opening)

        result = step_skill(self.skill, robot, self.waypoints, self.held, self.params)
        self.skill = result.state
        self.opening = self.skill.opening
        if result.reached:
            if phase == Phase.PRE_CLOSE:
                self.waypoints = align_pick(
                    observation, self.scene, self.batch, self.waypoints, self.wrist_calibration
                )
            elif phase == Phase.MOVE_TO_SLOT:
                self.waypoints = align_place(
                    observation, self.scene, self.batch, self.waypoints, self.wrist_calibration
                )
            self._advance(NEXT_PHASE[phase])
        elif result.timed_out:
            reason = f"skill.{phase}_timeout"
            if phase in (Phase.MOVE_TO_SLOT, Phase.LOWER):
                self._recover(reason, return_load=True)
            elif phase in (Phase.APPROACH, Phase.RETRACT):
                self.failure = reason
                self._advance("hold")
            else:
                self._recover(reason)
        return result.action

    def _after_lift(self, observation: Observation) -> np.ndarray:
        check = check_lift(observation, self.history, self.batch, self.checks)
        if check.status == LiftStatus.OK:
            self.held = check.held
            self._advance(Phase.MOVE_TO_SLOT)
        elif check.status in (LiftStatus.EMPTY, LiftStatus.WRONG_COUNT):
            self._recover(
                f"check.lift_{check.status}", return_load=check.status == LiftStatus.WRONG_COUNT
            )
        elif self.age >= self.checks.verify_budget:
            robot = self.history.robots[-1]
            self._recover(
                "check.lift_unknown", return_load=robot.touch.max() >= self.checks.empty_touch_n
            )
        return hold(self.opening)

    def _after_release(self, observation: Observation) -> np.ndarray:
        box = next(box for box in self.scene.targets if box.key == self.batch.target_key)
        result = check_release(observation, self.history, box, self.batch, self.checks)
        if result == ReleaseCheck.STILL_HELD:
            self.failure = "check.release_still_held"
            self._advance("open_retracted")
        elif result == ReleaseCheck.OK or self.age >= self.checks.verify_budget:
            self.release_confirmed = result == ReleaseCheck.OK
            self.failure = "" if self.release_confirmed else "check.release_unknown"
            self.last_source_column = self.batch.source_slots[0][0]
            self.skipped_source.clear()
            self.request = ObserveRequest(ScanScope.TARGET, self.batch.target_key)
            self._advance("observe")
        return hold(self.opening)

    def _recover_step(self, robot: RobotObservation) -> np.ndarray:
        phase = self.phase
        if phase == "relieve":
            goal = placement_goal(self.waypoints.target_high, self.held)
            next_phase = Phase.LOWER
        elif phase in ("return_high", "retreat_source"):
            goal = self.waypoints.source_high
            next_phase = "return_low" if phase == "return_high" else "open_source"
        elif phase == "return_low":
            goal = self.waypoints.pick
            next_phase = "open_source"
        elif phase in ("open_source", "open_retracted"):
            self.opening = 1.0
            if self.age >= self.checks.release_samples:
                if phase == "open_retracted":
                    self.request = ObserveRequest(ScanScope.TARGET, self.batch.target_key)
                    self._advance("observe")
                else:
                    self._advance("clear_source")
            return hold(self.opening)
        else:  # 先抬回源盒高点，再选择下一批。
            goal = self.waypoints.source_high
            next_phase = "hold" if self.retry_counts[self.batch] >= 3 else "observe"
            self.request = ObserveRequest(ScanScope.SOURCE)

        action, reached = servo(robot, goal, self.opening, 0.0035)
        if reached:
            if (
                next_phase == "hold"
                and not self.skipped_source
                and self.failure in ("check.source_wall", "check.lift_empty")
            ):
                self.skipped_source.add(self.batch.source_slots)
                next_phase = "observe"
            self._advance(next_phase)
        elif self.age >= self.params.phase_limit:
            self.failure += f"/skill.{phase}_timeout"
            self._advance("hold")
        return action

    def act(self, observation: Observation, task: str = "") -> np.ndarray:
        if observation.get("safety_stop", False):
            self.failure = "check.safety_stop"
            self._advance("hold")
            return hold(self.opening)
        try:
            robot = RobotObservation.from_observation(observation)
        except (KeyError, TypeError, ValueError):
            self.failure = "check.invalid_observation"
            self._advance("hold")
            return hold(self.opening)
        if self.calibration_pending:
            self.calibration_pending = False
            self.wrist_calibration = estimate_wrist_calibration(observation)
        self.age += 1
        self.history.add(robot)
        if isinstance(self.phase, Phase):
            return self._skill_step(observation, robot)
        if self.phase == "observe":
            return self._observe(observation, robot)
        if self.phase == "check_lift":
            return self._after_lift(observation)
        if self.phase == "check_release":
            return self._after_release(observation)
        if self.phase == "rescan":
            if self.age >= 20:
                self._advance("observe")
            return hold(self.opening)
        if self.phase in ("full", "hold"):
            return hold(self.opening)
        return self._recover_step(robot)


def make_policy(
    checkpoint: str | Path | None = None,
    *,
    device: str | None = None,
    params: SkillParams | None = None,
    checks: CheckParams | None = None,
) -> StateMachinePolicy:
    """构造默认全视觉状态机策略，仅依赖公开观测和课程公开几何。"""
    from .visual_entry import CourseVisualPolicy, CourseVisualProvider

    provider = CourseVisualProvider(checkpoint=checkpoint, device=device)
    return CourseVisualPolicy(provider, params=params, checks=checks)
