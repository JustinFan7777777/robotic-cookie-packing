"""按目标盒、列、行匹配连续空槽，优先搬运能装下的最大源批。"""

from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum

from .scene_state import Presence, SceneState, SlotKey, TiltClass, classify_tilt

BATCH_SIZE = 5


class PlanStatus(StrEnum):
    MOVE = "move"
    FULL = "full"
    RESCAN = "rescan"
    NO_MATCH = "no_match"


@dataclass(frozen=True)
class BatchPlan:
    source_slots: tuple[SlotKey, ...]
    target_key: int
    target_slots: tuple[SlotKey, ...]


@dataclass(frozen=True)
class PlanResult:
    status: PlanStatus
    batch: BatchPlan | None = None
    reason: str = ""


def _runs(keys: Iterable[SlotKey]) -> Iterator[tuple[SlotKey, ...]]:
    run: list[SlotKey] = []
    for key in sorted(keys):
        if run and key != (run[-1][0], run[-1][1] + 1):
            yield tuple(run)
            run.clear()
        run.append(key)
    if run:
        yield tuple(run)


def next_batch(
    scene: SceneState,
    *,
    min_count: int = BATCH_SIZE,
    max_count: int = BATCH_SIZE,
    skip_source: Collection[tuple[SlotKey, ...]] = (),
) -> PlanResult:
    if not 1 <= min_count <= max_count <= BATCH_SIZE:
        raise ValueError("批大小应满足 1 <= min_count <= max_count <= 5")
    if not scene.targets:
        return PlanResult(PlanStatus.RESCAN, reason="target_missing")

    sources = []
    possible_sources = []
    for slot in scene.source.slots:
        tilt = classify_tilt(slot.tilt_rad) if slot.tilt_rad is not None else slot.tilt_class
        if slot.presence == Presence.EMPTY or tilt == TiltClass.EXCLUDED:
            continue
        possible_sources.append(slot.key)
        if (
            slot.presence == Presence.OCCUPIED
            and slot.cookie_pose is not None
            and tilt in (TiltClass.UPRIGHT, TiltClass.LEANING)
        ):
            sources.append(slot.key)
    source_runs = tuple(run for run in _runs(sources) if len(run) >= min_count)
    longest_source = max(map(len, source_runs), default=0)
    source_limit = min(max_count, longest_source)
    possible_source = source_runs or any(len(run) >= min_count for run in _runs(possible_sources))

    all_full = True
    needs_scan = False
    for box in sorted(scene.targets, key=lambda box: box.key):
        upright = {
            slot.key
            for slot in box.slots
            if slot.occupancy == Presence.OCCUPIED and slot.upright is True
        }
        empty = {slot.key for slot in box.slots if slot.occupancy == Presence.EMPTY}
        unknown = {slot.key for slot in box.slots if slot.occupancy == Presence.UNKNOWN}
        unclear = unknown | {
            slot.key
            for slot in box.slots
            if slot.occupancy == Presence.OCCUPIED and slot.upright is None
        }
        if len(upright) >= box.quota:
            continue
        all_full = False
        room = box.quota - len(upright)
        for target in _runs(empty):
            count = min(len(target), room, source_limit)
            if count < min_count:
                continue
            # 同样大小的候选优先换列，再尝试该列里后移的起点。
            source = next(
                (
                    run[start : start + count]
                    for start in range(longest_source - count + 1)
                    for run in source_runs
                    if start + count <= len(run) and run[start : start + count] not in skip_source
                ),
                None,
            )
            if source is not None:
                return PlanResult(PlanStatus.MOVE, BatchPlan(source, box.key, target[:count]))
        could_fill = len(upright | unclear) >= box.quota
        could_move = (
            room >= min_count
            and bool(possible_source)
            and any(len(run) >= min_count for run in _runs(empty | unknown))
        )
        needs_scan |= could_fill or could_move

    if all_full:
        return PlanResult(PlanStatus.FULL)
    if needs_scan:
        return PlanResult(PlanStatus.RESCAN, reason="inventory_unknown")
    reason = "no_source_run" if not source_runs else "no_target_run"
    return PlanResult(PlanStatus.NO_MATCH, reason=reason)
