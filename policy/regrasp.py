"""Replan an exhausted empty-grasp recovery from a different visible source column."""

import os
from pathlib import Path

from aiagentproject.state_machine.scene_state import ObserveRequest, ScanScope
from placement import PlacementPolicy


class RegraspPolicy(PlacementPolicy):
    def reset(self, context=None):
        super().reset(context)
        self.exhausted_columns = set()
        self.recoveries = 0

    def _recover_step(self, robot):
        previous = self.phase
        action = super()._recover_step(robot)
        if not (
            previous == "clear_source"
            and self.phase == "hold"
            and self.failure == "check.lift_empty"
            and self.opening >= 0.95
            and self.recoveries < 3
        ):
            return action
        new = {self.batch.source_slots[0][0]}
        new.update(s[0][0] for s in self.skipped_source if s)
        all_columns = {s.key[0] for s in self.scene.source.slots}
        if not (all_columns - self.exhausted_columns - new):
            return action
        self.exhausted_columns.update(new)
        self.recoveries += 1
        self.request = ObserveRequest(ScanScope.SOURCE)
        self.event(
            "alternate_column",
            step=self._step,
            columns=sorted(self.exhausted_columns),
            failed_slots=list(self.batch.source_slots),
        )
        self._advance("observe")
        return action

    def _observe(self, observation, robot):
        if self.exhausted_columns and self.scene:
            for col in self.exhausted_columns:
                rows = sorted(s.key[1] for s in self.scene.source.slots if s.key[0] == col)
                for i in rows:
                    for count in range(1, 6):
                        self.skipped_source.add(tuple((col, i + j) for j in range(count)))
        return super()._observe(observation, robot)


def make_policy():
    out = os.environ.get("FXL_SCAN_FOLDER")
    return RegraspPolicy(Path(out) if out else None)
