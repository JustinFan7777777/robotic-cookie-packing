"""A3 源列 1 的观测闭环，两种放置方式共用抓取和阶段切换。"""

import mujoco
import numpy as np
from a3_dual_arm_sim.contracts import (
    EEF_POSE,
    FORCE,
    FRONT_IMAGE,
    LEFT_WRIST_IMAGE,
    RIGHT_WRIST_IMAGE,
    STATE,
    VELOCITY,
)
from a3_dual_arm_sim.controllers.batch_expert import A3CookieBatchExpert
from a3_dual_arm_sim.controllers.same_column_batch_expert import A3SameColumnBatchExpert as Expert

from .rgb_calibration import calibrated_boxes, wrist_camera
from .rgb_geometry import (
    CANONICAL,
    PITCH,
    camera,
    held_offset,
    locate_box,
    occupancy,
    refine_rows,
    table_color,
    target_rim_shift,
)


class RGBBatchPolicy:
    action_mode = "cartesian_delta"
    name = "RGB 闭环混合策略"
    _hold_command = A3CookieBatchExpert._hold_command

    def __init__(self, corrected=True):
        self.corrected = corrected

    def reset(self, context=None):
        self.phase_name = "select"
        self.batch = self.age = self.step = self.stable = 0
        self.opening = 1.0
        self.offsets = []
        self.offset = np.zeros(2)

    def advance(self, phase):
        self.phase_name, self.age, self.stable = phase, 0, 0

    def servo(self, point, rot, opening, speed):
        # 原专家的减速区与角速度，基于观测的 TCP 反馈控制。
        error = point - self.pose[:3]
        dist = np.linalg.norm(error)
        if dist < 0.020 and speed > 0.002:
            speed = max(0.0012, speed * dist / 0.020)
        act = self._hold_command(opening)
        act[:3] = error * min(1.0, speed / max(dist, 1e-9)) / 0.025
        q = np.empty(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(rot.ravel()))
        e = np.empty(3)
        mujoco.mju_subQuat(e, q, self.pose[3:7].astype(float))
        act[3:6] = e * min(1.0, 0.05 / max(np.linalg.norm(e), 1e-9)) / 0.1
        reached = dist < 0.0025 and np.linalg.norm(e) < 0.045 and self.velocity < 0.25
        return act, reached

    def select(self, obs):
        front = obs[FRONT_IMAGE]
        if self.step == 1:
            if any(np.ptp(obs[k]) == 0 for k in (FRONT_IMAGE, LEFT_WRIST_IMAGE, RIGHT_WRIST_IMAGE)):
                raise ValueError("评测入口必须启用三路相机")
            _, self.source, self.source_yaw = locate_box(
                front, camera("front"), np.array([0.175, 0.315]), True
            )
            _, self.box, self.yaw = locate_box(front, camera("front"), np.array([0.095, 0.1]))
            self.image_box, self.image_yaw = self.box.copy(), self.yaw
            self.source, self.source_yaw, self.box, self.yaw, self.calibration = calibrated_boxes(
                obs, self.source, self.source_yaw, self.box, self.yaw
            )
            self.side = -1
            self.table = table_color(obs[RIGHT_WRIST_IMAGE])
        elif self.batch and not self.retrying:
            left = occupancy(front, camera("front"), self.image_box, self.image_yaw)
            right = occupancy(
                obs[RIGHT_WRIST_IMAGE], camera("right", self.right), self.box, self.yaw
            )
            occupied = left + 0.2 * right
            self.side = (-1, 1)[int(occupied.argmin())] if np.ptp(occupied) > 0.15 else -self.side
        c, s = np.cos(self.source_yaw), np.sin(self.source_yaw)
        shift = np.array([[c, -s], [s, c]]) @ [-0.0756, -0.06625 + self.batch * 5 * PITCH]
        self.pick = np.r_[self.source + shift, 0.763824]
        self.high = self.pick + [0, 0, 0.082]
        self.offsets.clear()
        self.retrying = False
        self.bad_lift = 0
        self.wall_retries = 0
        self.offset[:] = 0
        self.opening = (4 * PITCH + 0.006333 - 0.0038) / 0.085
        self.advance("approach")

    def place_pose(self, clearance):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        xy = self.box + r[:2, :2] @ (np.array([self.side * 0.028, 0.0]) - self.offset)
        return np.r_[xy, 0.74975 + 0.0185 + 0.002 - 0.004676 + clearance], r @ CANONICAL

    def act(self, obs, task=""):
        self.step += 1
        self.pose = obs[EEF_POSE][:7]
        self.right = obs[EEF_POSE][7:]
        self.velocity = np.linalg.norm(obs[VELOCITY][:7])
        touch = obs[FORCE][12:14]
        grip = obs[STATE][7]
        wrist = obs[LEFT_WRIST_IMAGE]
        if self.phase_name == "select":
            self.select(obs)
        cam = wrist_camera(self.pose, self.calibration)
        phase = self.phase_name
        self.age += 1
        if phase == "approach":
            act, reached = self.servo(self.high, CANONICAL, 1.0, 0.015)
            if reached or (self.age >= 15 and np.linalg.norm(self.high - self.pose[:3]) < 0.009):
                self.advance("preclose")
            return act
        if phase == "preclose":
            act, _ = self.servo(self.high, CANONICAL, self.opening, 0.001)
            if abs(grip - self.opening) < 0.008:
                self.stable += 1
            else:
                self.stable = 0
            if self.stable >= 2:
                self.pick[1] += refine_rows(wrist, cam, self.pick[:2])
                self.high[:2] = self.pick[:2]
                self.advance("descend")
            return act
        if phase == "descend":
            dist = np.linalg.norm(self.pick - self.pose[:3])
            act, reached = self.servo(
                self.pick, CANONICAL, self.opening, 0.0035 if dist > 0.015 else 0.001
            )
            if reached or (dist < 0.004 and touch.max() > 0.5):
                self.advance("close")
            return act
        if phase == "close":
            if min(touch) < Expert.target_grip_force or (self.batch and self.opening > 0.33):
                self.opening = max(
                    Expert.min_grip_opening, self.opening - (0.006 if min(touch) < 0.5 else 0.003)
                )
            self.stable = self.stable + 1 if min(touch) >= Expert.stable_grip_force else 0
            act, _ = self.servo(self.pick, CANONICAL, self.opening, 0.0008)
            if self.stable >= 3 or (self.opening <= Expert.min_grip_opening and self.age >= 40):
                self.lift_z = self.pose[2]
                self.advance("lift")
            return act
        if phase == "lift":
            rise = self.pose[2] - self.lift_z
            if min(touch) < Expert.stable_grip_force:
                self.opening = max(Expert.min_grip_opening, self.opening - 0.001)
            act, reached = self.servo(
                self.high, CANONICAL, self.opening, 0.0018 if rise < 0.015 else 0.0035
            )
            if rise > 0.015 and self.age % 3 == 0:
                off = held_offset(wrist, cam, self.pose, self.table)
                if off is not None:
                    self.offsets.append(off)
                empty = min(touch) < 0.12 and grip < 0.32 and off is None
                self.bad_lift = self.bad_lift + 1 if empty else 0
                if self.bad_lift >= 2:
                    self.retrying = True
                    self.advance("retry")
                    return act
            if reached:
                if self.corrected and self.offsets:
                    self.offset = np.median(self.offsets[-5:], axis=0)
                self.advance("move")
            return act
        if phase == "retry":
            act, reached = self.servo(self.high, CANONICAL, 1.0, 0.0035)
            if reached:
                self.advance("select")
            return act
        if phase == "relieve":
            _, r = self.place_pose(0)
            act, reached = self.servo(self.relief, r, self.opening, 0.0035)
            if reached or self.pose[2] >= self.relief[2] - 0.003:
                shift = target_rim_shift(wrist, cam, self.box, self.yaw, self.side)
                self.box += shift
                self.advance("move")
            return act
        if phase in ("move", "lower", "open"):
            p, r = self.place_pose(0.060 if phase == "move" else 0.0)
            if phase == "open":
                self.opening = min(Expert.release_opening, self.opening + 0.015)
                p[2] = self.release_z
            speed = (
                0.005
                if phase == "move"
                else 0.003
                if np.linalg.norm(p - self.pose[:3]) > 0.015
                else 0.0012
            )
            act, reached = self.servo(p, r, self.opening, 0.001 if phase == "open" else speed)
            if phase == "lower" and touch.max() > Expert.MAX_INSERTION_FORCE_N:
                if abs(p[2] - self.pose[2]) < 0.009 or self.wall_retries:
                    self.release_z = max(p[2], self.pose[2])
                    self.advance("open")
                else:
                    self.wall_retries += 1
                    self.relief = self.pose[:3].copy() + [0, 0, 0.025]
                    self.advance("relieve")
                return self._hold_command(self.opening)
            if phase == "open" and self.age >= 8 and self.opening >= Expert.release_opening:
                self.retract = self.pose[:3] - r[:, 1] * 0.085
                self.advance("retract")
            elif phase == "move" and reached:
                self.box += target_rim_shift(wrist, cam, self.box, self.yaw, self.side)
                self.advance("lower")
            elif phase == "lower" and reached:
                self.release_z = p[2]
                self.advance("open")
            return act
        if phase == "retract":
            _, r = self.place_pose(0.0)
            act, reached = self.servo(self.retract, r, self.opening, 0.005)
            if reached:
                self.advance("verify")
            return act
        if phase == "verify" and self.age >= 6 and max(touch) < 0.5:
            self.batch += 1
            self.advance("select" if self.batch < 2 else "done")
        return self._hold_command(self.opening)
