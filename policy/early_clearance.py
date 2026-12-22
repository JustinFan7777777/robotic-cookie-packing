"""Set a clearance margin before descent into a column beside an already occupied batch."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from aiagentproject.state_machine.scene_state import Presence
from aiagentproject.state_machine.skills import Phase
from regrasp import RegraspPolicy


class EarlyClearance(RegraspPolicy):
    def _skill_step(self, observation, robot):
        previous = self.phase
        action = super()._skill_step(observation, robot)
        if previous != Phase.MOVE_TO_SLOT or self.phase != Phase.LOWER:
            return action
        slots = self.batch.target_slots
        if not 1 <= len(slots) < 5:
            return action
        box = next(b for b in self.scene.targets if b.key == self.batch.target_key)
        by_key = {s.key: s for s in box.slots}
        col = slots[0][0]
        if any(
            (1 - col, row) not in by_key or by_key[1 - col, row].occupancy != Presence.OCCUPIED
            for _, row in slots
        ):
            return action
        # Require a newly started column, where the nearby occupied bank is the sole lateral constraint.
        if any(s.occupancy == Presence.OCCUPIED for s in box.slots if s.key[0] == col):
            return action
        cfg = self.visual_provider.visual.config.cookie_transfer
        x = by_key[slots[0]].local_xy_m[0]
        spare = (
            cfg.target_bin_half_size_m[0]
            - abs(x)
            - cfg.cookie_half_size_m[0]
            - cfg.bin_wall_thickness_m
            - 0.002
        )
        if spare <= 0:
            return action
        dist = min(spare, 0.004)
        shift = box.pose.rotation[:, 0] * np.sign(x) * dist
        wp = self.waypoints
        self.waypoints = replace(
            wp,
            place=replace(wp.place, position_m=wp.place.position_m + shift),
            target_high=replace(wp.target_high, position_m=wp.target_high.position_m + shift),
        )
        self.event("prior_clearance", step=self._step, shift_mm=1000 * dist, batch=list(slots))
        return action


def make_policy():
    out = os.environ.get("FXL_SCAN_FOLDER")
    return EarlyClearance(Path(out) if out else None)
