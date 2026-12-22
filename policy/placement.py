"""Verify a disputed target pose from a second public wrist view before moving any cookies."""

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from aiagentproject.state_machine.skills import RobotObservation, servo
from aiagentproject.state_machine.visual_entry import course_geometries, detect_public_layout
from aiagentproject.vision.estimators import (
    EpisodeCalibration,
    _align_front,
    calibrate_episode,
    estimate_matches,
    locate_rim,
    public_views,
    templates,
)
from correction import candidate as previous_layout
from deploy import LocalCorrectionPolicy

from aiagentproject.rgb_geometry import camera


def proposal(obs):
    cfg, profile = detect_public_layout(obs)
    geoms = course_geometries()
    rotated = cfg is geoms["box_2x5_rotated_src54"]
    if not rotated and (profile != "calibrated" or len(templates(cfg)) != 2):
        return None
    if rotated and previous_layout(obs) is not None:
        return None
    alt = geoms["box_2x5_dense_src50"] if rotated else cfg
    cal = calibrate_episode(obs, alt, "calibrated")
    if cal.source is None:
        return None
    views = public_views(obs, cal)
    wrist = views[1]
    new = locate_rim(*wrist, templates(alt)[1])
    if rotated:
        original = locate_rim(*wrist, templates(cfg)[1])
        if new.score < original.score + 0.12:
            return None
    old = estimate_matches(views, alt, cal)[1]
    gap = np.linalg.norm(old.xy - new.xy)
    if new.score < 0.45 or gap < 0.006 or (cal.target and new.score < cal.target.score + 0.12):
        return None
    return alt, cal, new, old


class PlacementPolicy(LocalCorrectionPolicy):
    def reset(self, context=None):
        super().reset(context)
        self.scan_phase = "start"
        self.scan_age = 0
        self.applied = False

    def event(self, name, **kwargs):
        if self.folder is not None:
            with (self.folder / "scan-events.jsonl").open("a") as f:
                f.write(json.dumps({"event": name, **kwargs}) + "\n")

    def act(self, obs, task=""):
        if obs.get("safety_stop", False) or self.scan_phase == "done":
            return super().act(obs, task)
        robot = RobotObservation.from_observation(obs)
        if self.scan_phase == "start":
            result = proposal(obs)
            if result is None:
                self.scan_phase = "done"
                return super().act(obs, task)
            self.scan_config, self.initial_cal, self.first, self.old = result
            self.home = robot.pose()
            self.home_obs = {
                k: v.copy() if isinstance(v, np.ndarray) else v for k, v in obs.items()
            }
            self.scan_goal = replace(self.home, position_m=self.home.position_m + [0, -0.050, 0])
            self.scan_phase = "verify"
            self.event(
                "proposal",
                old_xy=self.old.xy.tolist(),
                proposed_xy=self.first.xy.tolist(),
                score=self.first.score,
            )
        self.scan_age += 1
        if self.scan_phase == "verify":
            action, reached = servo(robot, self.scan_goal, 1, 0.0035)
            if reached:
                second = locate_rim(
                    *public_views(obs, self.initial_cal)[1], templates(self.scan_config)[1]
                )
                agree = (
                    second.score >= 0.55
                    and np.linalg.norm(second.xy - self.first.xy) <= 0.003
                    and abs(second.yaw - self.first.yaw) <= np.deg2rad(3)
                )
                self.event(
                    "second_view", xy=second.xy.tolist(), score=second.score, agrees=bool(agree)
                )
                if agree and os.environ.get("FXL_SCAN_VARIANT", "corrected") == "corrected":
                    self.install(second)
                self.scan_phase = "return"
            elif self.scan_age >= 75:
                self.scan_phase = "return"
            return action
        action, reached = servo(robot, self.home, 1, 0.0035)
        if reached or self.scan_age >= 160:
            self.scan_phase = "done"
        return action

    def install(self, target):
        cfg = self.scan_config
        cal = self.initial_cal
        source_tpl, target_tpl = templates(cfg)
        front_image = public_views(self.home_obs, cal)[0][0]
        raw_front = camera("front")
        front_source = locate_rim(front_image, raw_front, source_tpl)
        front_target = locate_rim(front_image, raw_front, target_tpl)
        aligned = _align_front(
            raw_front, (front_source, front_target), (cal.source, target), source_tpl.rim_z
        )
        anchor = locate_rim(front_image, aligned, target_tpl)
        provider = self.visual_provider
        provider.visual.config = cfg
        provider.visual.profile = "calibrated"
        provider.visual.reset()
        provider.visual.calibration = EpisodeCalibration(
            cal.wrist, aligned, cal.source, target, anchor
        )
        provider._episode_configured = True
        self.audit_complete = True
        self.applied = True
        self.event("installed", xy=target.xy.tolist(), yaw=target.yaw)


def make_policy():
    out = os.environ.get("FXL_SCAN_FOLDER")
    return PlacementPolicy(Path(out) if out else None)
