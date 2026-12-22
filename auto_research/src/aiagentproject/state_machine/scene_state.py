"""场景快照及观测提供器契约，坐标单位为米和弧度。"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]
SlotKey = tuple[int, int]
Observation = dict[str, Any]
UPRIGHT_LIMIT = np.deg2rad(15)


class Presence(StrEnum):
    UNKNOWN = "unknown"
    EMPTY = "empty"
    OCCUPIED = "occupied"


class TiltClass(StrEnum):
    UNKNOWN = "unknown"
    UPRIGHT = "upright"
    LEANING = "leaning"
    EXCLUDED = "excluded"


def classify_tilt(angle: float) -> TiltClass:
    if angle > UPRIGHT_LIMIT + 1e-12:
        return TiltClass.EXCLUDED
    return TiltClass.LEANING if angle >= np.deg2rad(5) else TiltClass.UPRIGHT


@dataclass(frozen=True)
class Pose:
    position_m: Vector
    rotation: Vector

    @property
    def yaw_rad(self) -> float:
        return float(np.arctan2(self.rotation[1, 0], self.rotation[0, 0]))


@dataclass(frozen=True)
class SourceSlot:
    key: SlotKey
    nominal_local_xy_m: Vector
    presence: Presence
    cookie_pose: Pose | None = None
    tilt_rad: float | None = None
    tilt_class: TiltClass = TiltClass.UNKNOWN


@dataclass(frozen=True)
class SourceBox:
    pose: Pose
    slots: tuple[SourceSlot, ...]


@dataclass(frozen=True)
class TargetSlot:
    key: SlotKey
    local_xy_m: Vector
    occupancy: Presence
    upright: bool | None = None


@dataclass(frozen=True)
class TargetBox:
    key: int
    pose: Pose
    rows: int
    quota: int
    slots: tuple[TargetSlot, ...]


@dataclass(frozen=True)
class SceneGeometry:
    cookie_half_size_m: Vector
    source_floor_z_m: float
    source_wall_top_z_m: float
    target_floor_local_z_m: float
    target_cookie_center_local_z_m: float
    source_rim_half_size_m: tuple[float, float] = (0.1186, 0.1010833333)
    target_rim_half_size_m: tuple[float, float] | None = None
    target_wall_height_m: float = 0.026
    wall_thickness_m: float = 0.006


@dataclass(frozen=True)
class SceneState:
    source: SourceBox
    targets: tuple[TargetBox, ...]
    geometry: SceneGeometry


def slot_world(box: TargetBox, key: SlotKey, z_local_m: float) -> Vector:
    slot = next(slot for slot in box.slots if slot.key == key)
    return box.pose.position_m + box.pose.rotation @ np.r_[slot.local_xy_m, z_local_m]


class ScanScope(StrEnum):
    ALL = "all"
    SOURCE = "source"
    TARGET = "target"


@dataclass(frozen=True)
class ObserveRequest:
    scope: ScanScope = ScanScope.ALL
    target_key: int | None = None
    scan_arrived: bool = False


@dataclass(frozen=True)
class SceneUpdate:
    scene: SceneState | None
    scan_box_pose: Pose | None = None


class SceneProvider(Protocol):
    def reset(self) -> None: ...

    def observe(self, observation: Observation, request: ObserveRequest) -> SceneUpdate: ...
