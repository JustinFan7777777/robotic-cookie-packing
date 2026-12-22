"""Recover a repeatable one-cookie overgrasp after the parent exhausts all retries."""

import os
from dataclasses import replace
from pathlib import Path

from aiagentproject.state_machine.checks import LiftStatus, check_lift
from aiagentproject.state_machine.scene_state import ObserveRequest, Presence, ScanScope
from aiagentproject.state_machine.skills import Phase, build_waypoints, hold
from early_clearance import EarlyClearance


class CountRecovery(EarlyClearance):
    def reset(self, context=None):
        super().reset(context)
        self.count_history = {}
        self.recheck = None
        self.attempted_rechecks = set()

    def _recover_step(self, robot):
        previous = self.phase
        action = super()._recover_step(robot)
        if (
            previous != "clear_source"
            or self.phase != "hold"
            or self.failure != "check.lift_wrong_count"
        ):
            return action
        counts = self.count_history.get(self.batch, [])
        wanted = len(self.batch.source_slots) + 1
        if (
            wanted <= 5
            and counts[-3:] == [wanted] * 3
            and self.opening >= 0.95
            and self.batch not in self.attempted_rechecks
            and len(self.attempted_rechecks) < 2
        ):
            self.recheck = self.batch
            self.attempted_rechecks.add(self.batch)
            self.request = ObserveRequest(ScanScope.SOURCE)
            self.event(
                "request_count_recheck", step=self._step, expected=wanted - 1, measured=wanted
            )
            self._advance("observe")
        return action

    def _after_lift(self, observation):
        # A parent phase transition clears the tactile history. Sample before advancing.
        result = check_lift(observation, self.history, self.batch, self.checks)
        if (
            self.recheck is not None
            and self.batch == self.recheck
            and (
                result.status == LiftStatus.WRONG_COUNT
                and result.held.count == len(self.batch.source_slots) + 1
            )
        ):
            self.recheck = None
            if self._extend_target(result.held):
                return hold(self.opening)
        action = super()._after_lift(observation)
        if self.phase == "return_high" and self.failure == "check.lift_wrong_count":
            self.count_history.setdefault(self.batch, []).append(result.held.count)
        return action

    def _extend_target(self, held):
        box = next(b for b in self.scene.targets if b.key == self.batch.target_key)
        slots = self.batch.target_slots
        if sum(s.occupancy == Presence.OCCUPIED for s in box.slots) + held.count > box.quota:
            return False
        empty = {s.key for s in box.slots if s.occupancy == Presence.EMPTY}
        col, row = slots[-1]
        extended = slots + ((col, row + 1),)
        if not set(extended) <= empty:
            return False
        # Start a clean target column to avoid widening the jaws against an existing batch.
        if any(s.key[0] == col and s.occupancy == Presence.OCCUPIED for s in box.slots):
            return False
        self.batch = replace(self.batch, target_slots=extended)
        wp = build_waypoints(self.scene, self.batch, self.params)
        pitch = 2 * self.scene.geometry.cookie_half_size_m[1]
        self.waypoints = replace(
            wp, release_opening=min(1.0, wp.release_opening + pitch / self.params.jaw_travel_m)
        )
        self.held = held
        self.event(
            "reslot_overgrasp",
            step=self._step,
            planned=len(self.batch.source_slots),
            measured=held.count,
            target=extended,
        )
        self._advance(Phase.MOVE_TO_SLOT)
        return True


def make_policy():
    out = os.environ.get("FXL_SCAN_FOLDER")
    return CountRecovery(Path(out) if out else None)
