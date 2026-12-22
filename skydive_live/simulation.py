"""Run one supervised A3 episode on a3-simulator. stdin/stdout carry JSON over SSH."""

import base64
import hashlib
import json
import os
import select
import sys
import time
from dataclasses import replace

import cv2
import numpy as np
import torch
from a3_dual_arm_sim.contracts import (
    EEF_POSE,
    FRONT_IMAGE,
    LEFT_WRIST_IMAGE,
    RIGHT_WRIST_IMAGE,
)
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from aiagentproject.rgb_geometry import pixels
from aiagentproject.state_machine.checks import check_lift
from aiagentproject.state_machine.planner import PlanStatus, next_batch
from aiagentproject.state_machine.skills import Phase, build_waypoints, hold
from rim_pick import RimPick

COLUMNS = "ABCD"
WAIT_SECONDS = 600
START = time.monotonic()


class Cancelled(Exception):
    pass


def send(kind, **values):
    print(json.dumps({"kind": kind, **values}, separators=(",", ":")), flush=True)


def jpeg(rgb):
    ok, data = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]
    )
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(data).decode("ascii")


def source_view(obs, scene, camera):
    """Rectify live front RGB at cookie-top height. No object IDs or simulator poses."""
    centers = [
        np.mean([s.nominal_local_xy_m[0] for s in scene.source.slots if s.key[0] == i])
        for i in range(4)
    ]
    pitch = (centers[-1] - centers[0]) / 3
    xs = np.linspace(centers[0] - pitch / 2, centers[-1] + pitch / 2, 400)
    x, y = np.meshgrid(xs, np.linspace(0.099, -0.099, 352))
    pose = scene.source.pose
    local = np.stack((x, y, np.zeros_like(x)), axis=-1)
    world = local @ pose.rotation.T + pose.position_m
    world[..., 2] = scene.geometry.source_floor_z_m + 2 * scene.geometry.cookie_half_size_m[2]
    uv = pixels(world, camera, obs[FRONT_IMAGE].shape)
    return cv2.remap(obs[FRONT_IMAGE], uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)


class ColumnSelector:
    """Limit a single planner call to the selected source column."""

    def __init__(self, policy):
        self.policy = policy

    def reset(self):
        self.policy.visual_provider.reset()

    def observe(self, obs, request):
        p = self.policy
        update = p.visual_provider.observe(obs, request)
        scene = update.scene
        if scene is None or update.scan_box_pose is not None:
            return update
        if next_batch(scene, min_count=1, skip_source=p.skipped_source).status != PlanStatus.MOVE:
            return update
        # Keep the original SceneState intact for alignment, memory and rim checks.
        crop = source_view(obs, scene, p.visual_provider.visual.calibration.front_camera)
        message = "Choose a visible column with a continuous group of five cookies."
        while True:
            column = p.ask(obs, "pick", list(COLUMNS), message, source=jpeg(crop))
            col = COLUMNS.index(column)
            blocked = {
                tuple((s.key[0], s.key[1] + j) for j in range(n))
                for s in scene.source.slots
                if s.key[0] != col
                for n in range(1, 6)
            }
            candidate = next_batch(scene, min_count=1, skip_source=p.skipped_source | blocked)
            if candidate.status == PlanStatus.MOVE and candidate.batch.source_slots[0][0] == col:
                p.temporary = blocked - p.skipped_source
                p.skipped_source.update(p.temporary)
                p.selection = column
                p.message = f"Approaching column {column}."
                return update
            message = f"No feasible batch in {column}. Inspect the tray and choose again."
            send("rejected", step=p.tick, choice=column, reason="no_feasible_batch")


class Guided(RimPick):
    def __init__(self, short_pick=0):
        super().__init__()
        self.short_pick = short_pick
        self.attempt = 0
        self.motion_batch = None
        self.retry_plan = None
        self.decision_step = None
        self.provider = ColumnSelector(self)
        self.tick = 0
        self.selection = None
        self.last_sent = 0.0
        self.message = "Locating both trays."
        self.ticket = 0
        self.done_wait = 0
        self.finished = False
        self.history_prev = None

    def frame(self, obs, gate=None, **extra):
        self.last_sent = time.monotonic()
        send(
            "frame",
            step=self.tick,
            phase=str(self.phase),
            sim=round(float(obs["time"]), 3),
            tcp=np.round(obs[EEF_POSE][:3] * 1000, 2).tolist(),
            column=self.selection,
            message=self.message,
            gate=gate,
            front=jpeg(obs[FRONT_IMAGE]),
            wrist=jpeg(obs[LEFT_WRIST_IMAGE]),
            right=jpeg(obs[RIGHT_WRIST_IMAGE]),
            **extra,
        )

    def ask(self, obs, gate, choices, question, **extra):
        self.ticket += 1
        self.message = question
        self.frame(obs, gate, ticket=self.ticket, choices=choices, **extra)
        start = time.monotonic()
        if not select.select([sys.stdin], [], [], WAIT_SECONDS)[0]:
            raise Cancelled("Decision timed out")
        line = sys.stdin.readline()
        if not line:
            raise Cancelled("Client disconnected")
        response = json.loads(line)
        if response.get("ticket") != self.ticket or response.get("choice") not in choices:
            raise Cancelled("Invalid or expired decision")
        action = response["choice"]
        send(
            "accepted",
            step=self.tick,
            ticket=self.ticket,
            choice=action,
            wait=round(time.monotonic() - start, 3),
        )
        return action

    def _observe(self, observation, robot):
        self.temporary = set()
        self.selection = None
        try:
            result = super()._observe(observation, robot)
        finally:
            self.skipped_source.difference_update(self.temporary)
        if self.phase == Phase.APPROACH:
            assert COLUMNS[self.batch.source_slots[0][0]] == self.selection
            self.attempt += 1
            self.motion_batch = None
            if self.retry_plan is not None:
                scene, batch = self.retry_plan
                self.retry_plan = None
                if (
                    batch.source_slots[0][0] == self.batch.source_slots[0][0]
                    and batch.target_key == self.batch.target_key
                    and batch.target_slots == self.batch.target_slots
                ):
                    # The gripper may occlude the returned rows on the new scan.
                    # Restore the last visual estimate and realign with fresh wrist RGB.
                    self.scene = replace(self.scene, source=scene.source)
                    self.batch = batch
                    self.waypoints = build_waypoints(self.scene, batch, self.params)
                    send("retry", step=self.tick, attempt=self.attempt, pick=batch.source_slots)
            if self.attempt == self.short_pick and len(self.batch.source_slots) == 5:
                # Only the source motion receives a narrow grasp. The task plan,
                # wrist prompt, tactile checker and target still expect five.
                self.motion_batch = replace(
                    self.batch,
                    source_slots=self.batch.source_slots[:2],
                    target_slots=self.batch.target_slots[:2],
                )
                self.waypoints = build_waypoints(self.scene, self.motion_batch, self.params)
                send(
                    "perturbation",
                    step=self.tick,
                    attempt=self.attempt,
                    original=5,
                    requested=2,
                    slots=self.motion_batch.source_slots,
                )
            send(
                "plan",
                step=self.tick,
                column=self.selection,
                pick=self.batch.source_slots,
                place=self.batch.target_slots,
            )
        return result

    def _skill_step(self, observation, robot):
        if self.motion_batch is None or self.phase not in (
            Phase.APPROACH,
            Phase.PRE_CLOSE,
            Phase.DESCEND,
            Phase.CLOSE,
            Phase.LIFT,
        ):
            return super()._skill_step(observation, robot)
        # Wrist alignment during PRE_CLOSE must use the same source subset.
        nominal = self.batch
        try:
            self.batch = self.motion_batch
            return super()._skill_step(observation, robot)
        finally:
            self.batch = nominal

    def _after_lift(self, observation):
        # An operator can veto a carry. A request to carry cannot override V1's contact checks.
        if self.age == self.checks.lift_samples:
            self.lift_choice = self.ask(
                observation,
                "lift",
                ["carry", "return"],
                "Inspect the left wrist. Carry the planned load or return it to the tray.",
                planned=len(self.batch.source_slots),
            )
            self.decision_step = self.tick
            verdict = check_lift(observation, self.history, self.batch, self.checks)
            send(
                "tactile",
                step=self.tick,
                ticket=self.ticket,
                attempt=self.attempt,
                status=str(verdict.status),
                count=verdict.held.count,
            )
            if self.lift_choice == "return":
                self.retry_plan = (self.scene, self.batch)
        action = super()._after_lift(observation)
        if self.phase != "check_lift":
            send(
                "controller",
                step=self.tick,
                ticket=self.ticket,
                attempt=self.attempt,
                phase=str(self.phase),
                reason=self.failure,
                choice=self.lift_choice,
            )
        if self.phase == Phase.MOVE_TO_SLOT:
            if self.lift_choice == "return":
                self._recover("operator.return", return_load=True)
                self.message = "Returning to the tray. Select the same column to retry."
                return hold(self.opening)
            self.message = "Carry approved. Moving to the target."
        elif self.phase != "check_lift":
            if self.phase != "return_high":
                self.retry_plan = None
            self.message = "Lift check failed. The controller is recovering."
        return action

    def _recover_step(self, robot):
        # A full opening next to the row can displace the remaining cookies.
        # Open just beyond insertion width, rise, then open fully at approach.
        if self.phase == "open_source" and self.retry_plan is not None:
            self.opening = min(1.0, max(self.opening, self.waypoints.insert_opening + 0.072))
            if self.age >= self.checks.release_samples:
                self._advance("clear_source")
            return hold(self.opening)
        return super()._recover_step(robot)

    def act(self, obs, task=""):
        if select.select([sys.stdin], [], [], 0)[0]:
            raise Cancelled("Client stopped the simulation")
        if self.phase in ("hold", "full"):
            self.done_wait += 1
            if self.done_wait > 30:
                self.finished = True
        if self.phase != self.history_prev or time.monotonic() - self.last_sent >= 0.09:
            self.frame(obs)
            self.history_prev = self.phase
        previous = self.phase
        action = super().act(obs, task)
        if self.phase != previous:
            send(
                "phase",
                step=self.tick,
                phase=str(self.phase),
                column=self.selection,
                delta=np.round(action[:3], 6).tolist(),
                error=self.failure,
            )
        if self.phase == Phase.APPROACH and self.age == 1:
            send("approach", step=self.tick, column=self.selection, action=action.tolist())
        if self.phase == Phase.OPEN:
            self.message = "Releasing the load into the target tray."
        if self.phase == Phase.RETRACT:
            self.message = "Withdrawing the gripper and checking placement."
        self.tick += 1
        return action


def cookie_axes(env):
    return env.data.xmat[list(env._cookie_bodies)].reshape(-1, 3, 3)[:, :, 2].copy()


def alignment(axes, ids):
    """Measure the spread of the cookies' local vertical axes, ignoring a common tilt."""
    directions = axes[ids]
    if not ids:
        return {"axes": [], "angles_deg": []}
    center = np.median(directions, axis=0)
    center /= np.linalg.norm(center)
    # A half turn leaves the rectangular cookie aligned.
    angles = np.degrees(np.arccos(np.clip(np.abs(directions @ center), 0, 1)))
    return {"axes": directions.round(8).tolist(), "angles_deg": angles.round(2).tolist()}


SLIP = (50.0, -18.0, 0.0)
# Zero-based member in ascending Y order, local Y angle, world X/Z offsets in mm.
POSE_ERRORS = {
    "tilt": (2, -50.0, -13.0, 0.0),
    "slip": (2, *SLIP),
    "reference": (2, *SLIP),
    "reverse": (2, -40.0, 22.0, 6.0),
    "slide": (2, 0.0, -22.0, -5.0),
    "offset": (1, 40.0, -16.0, -6.0),
}


def install_tilt(env, audit, attempt, profile="tilt"):
    """Apply one pose offset before the first check sample. Leave subsequent dynamics free."""
    import mujoco

    step = env.step

    def disturbed_step(*args, **kwargs):
        if audit.attempt == attempt and audit.policy.phase == "check_lift":
            env.step = step
            xyz = env.cookie_positions
            ids = np.flatnonzero(xyz[:, 2] - audit.reference[:, 2] > 0.035)
            if len(ids) != 5:
                send("tilt_skipped", step=audit.step, attempt=attempt, raised=len(ids))
                return step(*args, **kwargs)
            member, angle, dx, dz = POSE_ERRORS[profile]
            obj = int(ids[np.argsort(xyz[ids, 1])[member]])
            adr = int(env.model.jnt_qposadr[env._cookie_joints[obj]])
            pose = env.data.qpos[adr : adr + 7]
            theta = np.deg2rad(angle) / 2
            rotation = np.array([np.cos(theta), 0, np.sin(theta), 0])
            before = pose.copy()
            mujoco.mju_mulQuat(pose[3:], before[3:], rotation)
            pose[0] += dx / 1000
            pose[2] += dz / 1000
            audit.disturbed_id = obj
            mujoco.mj_forward(env.model, env.data)
            send(
                "perturbation",
                step=audit.step,
                attempt=attempt,
                mode=profile,
                member=member,
                object_id=obj,
                local_y_deg=angle,
                world_x_mm=dx,
                world_z_mm=dz,
                before=before.tolist(),
                after=pose.tolist(),
            )
        return step(*args, **kwargs)

    env.step = disturbed_step


class LiftAudit:
    """Read simulator truth only in the evaluator hook, after the chosen action.

    env has advanced one step. The saved pre-action positions correspond to
    the image on which the operator made the decision. No signals go to policy.
    """

    def __init__(self, policy):
        self.policy = policy
        self.step = 0
        self.attempt = 0
        self.previous = ""
        self.last = None
        self.axes = None
        self.reference = None
        self.raised = []
        self.disturbed_id = None
        self.digest = None

    def add_frame(self, *args, phase, env, **kwargs):
        current = phase.split(":")[0]
        xyz = env.cookie_positions
        if current == "approach" and self.previous != current:
            self.attempt += 1
            self.reference = xyz
            self.raised = []
        if current == "check_lift":
            # Fingerprints compare the simulated poses and velocities before either branch.
            self.digest = hashlib.sha256(
                env.data.qpos.tobytes() + env.data.qvel.tobytes()
            ).hexdigest()
        if self.step == self.policy.decision_step:
            dz = (self.last[:, 2] - self.reference[:, 2]) * 1000
            ids = np.flatnonzero(dz > 35).tolist()
            send(
                "decision_audit",
                step=self.step,
                attempt=self.attempt,
                ids=ids,
                state_sha256=self.digest,
                positions_mm=(1000 * self.last[ids]).round(3).tolist(),
                **alignment(self.axes, ids),
                dz_mm=dz.round(2).tolist(),
            )
        if self.previous == "check_lift" and current != self.previous:
            dz = (self.last[:, 2] - self.reference[:, 2]) * 1000
            self.raised = np.flatnonzero(dz > 35).tolist()
            send(
                "lift_audit",
                step=self.step,
                attempt=self.attempt,
                ids=self.raised,
                dz_mm=dz.round(2).tolist(),
            )
        if self.previous == "clear_source" and current != self.previous:
            shift = (xyz[self.raised] - self.reference[self.raised]) * 1000
            send(
                "return_audit",
                step=self.step,
                attempt=self.attempt,
                ids=self.raised,
                shift_mm=shift.round(2).tolist(),
                **alignment(cookie_axes(env), self.raised),
            )
        if self.disturbed_id is not None and current != self.previous and hasattr(env, "_active"):
            i = self.disturbed_id
            send(
                "object_audit",
                step=self.step,
                phase=current,
                object_id=i,
                position_mm=(1000 * xyz[i]).round(2).tolist(),
                tilt_deg=round(float(env._tilt_degrees()[i]), 2),
                in_source=bool(env._cookie_inside_source(i)),
                accepted_target=bool(env._cookie_inside_target(i)),
            )
        self.last = xyz
        self.axes = cookie_axes(env)
        self.previous = current
        self.step += 1


def run():
    import mujoco
    from OpenGL import GL

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    task, seed = sys.argv[1], int(sys.argv[2])
    bench = make_cookie_benchmark(task, protocol="course-v1", profile="basic", source_column="1")
    policy = Guided(int(sys.argv[3]))
    env = bench.create_env(render_cameras=True)
    try:
        send("ready", pid=os.getpid(), task=task, seed=seed, mujoco=mujoco.__version__)
        audit = LiftAudit(policy)
        profile = sys.argv[5] if len(sys.argv) > 5 else "tilt"
        if len(sys.argv) > 4 and int(sys.argv[4]):
            install_tilt(env, audit, int(sys.argv[4]), profile)
        row = bench.run_episode(policy, seed, env=env, diagnostic=audit)
        if profile != "tilt":
            active = np.flatnonzero(env._active).tolist()
            send(
                "terminal_audit",
                target_ids=[i for i in active if env._cookie_inside_target(i)],
                source_ids=[i for i in active if env._cookie_inside_source(i)],
                tilt_deg=env._tilt_degrees().round(2).tolist(),
                metrics=json.loads(json.dumps(env._scenario_metrics(), default=lambda v: v.item())),
            )
        # Read the last frame and the evaluator outcome only after control has ended.
        vendor = GL.glGetString(GL.GL_RENDERER)
        send(
            "result",
            success=bool(row.success),
            score=int(row.score),
            goal=int(row.max_score),
            steps=int(row.steps),
            reason=row.failure_reason,
            elapsed=round(time.monotonic() - START, 2),
            renderer=vendor.decode() if vendor else "unknown",
            front=jpeg(env._render_camera("front")),
            wrist=jpeg(env._render_camera("left_wrist")),
            right=jpeg(env._render_camera("right_wrist")),
        )
    finally:
        env.close()


if __name__ == "__main__":
    try:
        run()
    except Cancelled as error:
        send("cancelled", reason=str(error))
