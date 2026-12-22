"""Tilt a short isolated outer-column grasp only within two row pitches of the positive end."""

import os
from dataclasses import replace
from pathlib import Path

from aiagentproject.state_machine.scene_state import Presence
from aiagentproject.state_machine.skills import Phase, build_waypoints
from count_recovery import CountRecovery


class RimPick(CountRecovery):
    def _observe(self, observation, robot):
        action = super()._observe(observation, robot)
        if self.phase != Phase.APPROACH:
            return action
        slots = self.batch.source_slots
        col = slots[0][0]
        if (
            col != len(self.params.column_pitch_deg) - 1
            or len(slots) > 3
            or self.scene.source.pose.position_m[0] >= 0.185
        ):
            return action
        states = {slot.key: slot.presence for slot in self.scene.source.slots}
        last_row = max(row for column, row in states if column == col)
        if last_row - slots[-1][1] > 2:
            return action
        neighbors = ((col, slots[0][1] - 1), (col, slots[-1][1] + 1))
        if any(states.get(k, Presence.EMPTY) != Presence.EMPTY for k in neighbors):
            return action
        params = replace(self.params, column_pitch_deg=(*self.params.column_pitch_deg[:-1], -50))
        self.waypoints = build_waypoints(self.scene, self.batch, params)
        self.event("rim_outer_pick", step=self._step, pitch_deg=-50, source=slots)
        return action


def make_policy():
    out = os.environ.get("FXL_SCAN_FOLDER")
    return RimPick(Path(out) if out else None)
