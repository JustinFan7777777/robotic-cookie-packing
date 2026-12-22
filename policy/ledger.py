"""Reconcile a full-column release with visually observed extra cookies in the next column."""

import json

import numpy as np
from a3_dual_arm_sim.contracts import EEF_POSE
from aiagentproject.state_machine.scene_state import Presence
from aiagentproject.state_machine.visual_entry import CourseVisualProvider

THRESHOLD = 0.98


def extras_after_release(prior, occupied, planned):
    """Return a contiguous partial deposit in the unplanned column of an empty 2x5 box."""
    if len(prior) != 10 or any(prior.values()) or len(planned) != 5:
        return ()
    columns = {x for x, _ in planned}
    if len(columns) != 1 or not all(occupied.get(k, 0) >= THRESHOLD for k in planned):
        return ()
    extra = sorted(k for k, p in occupied.items() if k not in planned and p >= THRESHOLD)
    if not 1 <= len(extra) < 5 or len({k[0] for k in extra}) != 1 or extra[0][0] in columns:
        return ()
    if extra[-1][1] - extra[0][1] + 1 != len(extra):
        return ()
    return tuple(extra)


class CheckedProvider(CourseVisualProvider):
    def __init__(self, folder, variant):
        self.folder = folder
        self.variant = variant
        self.earlier = None
        self.latest = None
        super().__init__()

    def reset(self):
        self.earlier = None
        self.latest = None
        super().reset()

    def observe(self, observation, request):
        self.latest = observation
        return super().observe(observation, request)

    def _resolve_pending_release(self, scene, probs, cookie_pitch):
        pending = self._pending_release
        candidates = ()
        if pending and self._ledger and len(scene.targets) == 1:
            box = scene.targets[0]
            prior = {k: v == Presence.OCCUPIED for k, v in self._ledger[box.key].items()}
            occupancy = {k: p for (b, k), p in probs.items() if b == box.key}
            candidates = extras_after_release(prior, occupancy, set(pending.target_slots))
        resolved, conflicts = super()._resolve_pending_release(scene, probs, cookie_pitch)
        if candidates:
            earlier = {}
            delta = 0.0
            if self.earlier is not None:
                delta = float(
                    np.linalg.norm(self.latest[EEF_POSE][:3] - self.earlier[EEF_POSE][:3])
                )
                final_probs = self.visual.last_target_probs
                try:
                    self.visual.predict(self.earlier)
                    earlier = self.visual.last_target_probs.copy()
                finally:
                    self.visual.last_target_probs = final_probs
            both = delta >= 0.008 and all(
                earlier.get((box.key, k), 0.0) >= THRESHOLD for k in candidates
            )
            apply = self.variant == "single-view" or both
            if apply:
                for k in candidates:
                    self._ledger[box.key][k] = Presence.OCCUPIED
                    resolved.add((box.key, k))
            if self.folder is not None:
                with (self.folder / "extra-events.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            {
                                "step": self._step,
                                "slots": candidates,
                                "earlier_prob": [earlier.get((box.key, k)) for k in candidates],
                                "move_mm": 1000 * delta,
                                "apply": bool(apply),
                            }
                        )
                        + "\n"
                    )
        return resolved, conflicts
