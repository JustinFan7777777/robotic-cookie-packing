"""离线比较视觉候选与逐帧 SceneState，或导出采集对齐检查图。"""

import argparse
import json
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from aiagentproject.rgb_geometry import pixels
from aiagentproject.state_machine.scene_state import Presence, TiltClass

from .collect import IMAGE_KEYS, make_benchmark, read_sample
from .estimators import (
    RimMatch,
    calibrate_episode,
    estimate,
    estimate_inventory,
    public_views,
    target_base_z,
    templates,
)

MIN_RIM_SCORE = 0.12
PRESENCE_CLASSES = ("empty", "occupied")
TILT_CLASSES = ("pickable", "excluded")
SOURCE_DECISIONS = ("pickable", "unpickable")
POSITION_GATE_PITCH = 0.25
YAW_GATE_DEG = 2.0
CLASS_RECALL_GATE = 0.98


def family(task):
    if task in ("2x5", "2x10"):
        return f"standard-{task}"
    if task in ("prefilled", "two-boxes", "rotated-target", "variable-prefill"):
        return "bonus"
    return "expanded-2x10" if task.startswith("2x10-") else "expanded-2x5"


def pose_error(match, pose):
    """偏航误差按有向角度计算，保留 180° 翻转带来的槽号错误。"""
    truth = _labeled_rim(pose)
    difference = (match.yaw - truth.yaw + np.pi) % (2 * np.pi) - np.pi
    return (
        1000 * float(np.linalg.norm(match.xy - truth.xy)),
        float(abs(np.rad2deg(difference))),
    )


def _labeled_rim(pose):
    rotation = pose["rotation"]
    yaw = np.arctan2(rotation[1][0], rotation[0][0])
    return RimMatch(np.array(pose["position_m"][:2]), yaw, 1.0)


def slot_pitch_mm(slots, local_field):
    rows = sorted({slot[local_field][1] for slot in slots})
    return float(1000 * np.min(np.diff(rows)))


def summarize_pose(values):
    if not values:
        return None
    xy, yaw, normalized_xy, scores = np.array(values).T
    detected = scores >= MIN_RIM_SCORE
    xy_gate = np.percentile(normalized_xy, 95)
    yaw_gate = np.percentile(yaw, 95)
    return {
        "n": len(values),
        "detected": int(detected.sum()),
        "xy_mm_mean": float(xy.mean()),
        "xy_mm_p95": float(np.percentile(xy, 95)),
        "yaw_deg_mean": float(yaw.mean()),
        "yaw_deg_p95": float(yaw_gate),
        "xy_pitch_p95": float(xy_gate),
        "passes_offline_gate": bool(
            detected.all() and xy_gate <= POSITION_GATE_PITCH and yaw_gate <= YAW_GATE_DEG
        ),
    }


def summarize_confusion(counts, classes):
    columns = (*classes, Presence.UNKNOWN.value)
    matrix = {truth: {pred: counts.get((truth, pred), 0) for pred in columns} for truth in classes}
    total = sum(sum(row.values()) for row in matrix.values())
    recall = {
        truth: row[truth] / sum(row.values()) if sum(row.values()) else None
        for truth, row in matrix.items()
    }
    return {
        "n": total,
        "accuracy": sum(row[key] for key, row in matrix.items()) / total if total else None,
        "unknown": sum(row["unknown"] for row in matrix.values()),
        "confusion": matrix,
        "recall": recall,
        "passes_offline_gate": all(
            value is not None and value >= CLASS_RECALL_GATE for value in recall.values()
        ),
    }


def tilt_decision(tilt):
    if tilt in (TiltClass.UPRIGHT, TiltClass.LEANING):
        return "pickable"
    return tilt


def source_decision(presence, tilt):
    if presence == Presence.EMPTY or tilt == TiltClass.EXCLUDED:
        return "unpickable"
    if presence == Presence.OCCUPIED and tilt_decision(tilt) == "pickable":
        return "pickable"
    return Presence.UNKNOWN


class Metrics:
    def __init__(self):
        self.frames = 0
        self.pose = defaultdict(list)
        self.source_presence = Counter()
        self.source_pickability = Counter()
        self.source_tilt = Counter()
        self.target_occupancy = Counter()

    def add(self, task, scene, prediction):
        matches, source_slots, targets = prediction
        self.add_pose("source", matches[0], scene["source"], "nominal_local_xy_m")
        for box, match in zip(scene["targets"], matches[1:], strict=True):
            self.add_pose("target", match, box, "local_xy_m")
            if task == "rotated-target":
                self.add_pose("rotated_target", match, box, "local_xy_m")
        self.add_slots(scene, source_slots, targets)

    def add_slots(self, scene, source_slots, targets):
        self.frames += 1
        for slot in scene["source"]["slots"]:
            presence, tilt = source_slots[tuple(slot["key"])]
            self.source_presence[slot["presence"], presence] += 1
            truth = source_decision(slot["presence"], slot["tilt_class"])
            self.source_pickability[truth, source_decision(presence, tilt)] += 1
            if slot["presence"] == Presence.OCCUPIED:
                self.source_tilt[tilt_decision(slot["tilt_class"]), tilt_decision(tilt)] += 1
        for box, slots in zip(scene["targets"], targets, strict=True):
            for slot in box["slots"]:
                presence, _ = slots[tuple(slot["key"])]
                self.target_occupancy[slot["occupancy"], presence] += 1

    def add_pose(self, name, match, box, local_field):
        xy, yaw = pose_error(match, box["pose"])
        pitch = slot_pitch_mm(box["slots"], local_field)
        self.pose[name].append((xy, yaw, xy / pitch, match.score))

    def report(self):
        return {
            **self.slot_report(),
            "pose": {name: summarize_pose(values) for name, values in self.pose.items()},
        }

    def slot_report(self):
        return {
            "frames": self.frames,
            "source_presence": summarize_confusion(self.source_presence, PRESENCE_CLASSES),
            "source_pickability": summarize_confusion(self.source_pickability, SOURCE_DECISIONS),
            "source_tilt": summarize_confusion(self.source_tilt, TILT_CLASSES),
            "target_occupancy": summarize_confusion(self.target_occupancy, PRESENCE_CLASSES),
        }


@cache
def _config(task, profile):
    return make_benchmark(task, profile).config


def _load_episodes(stage):
    manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != 1:
        raise ValueError(f"未知的清单版本：{stage}")
    return manifest["episodes"]


def evaluate(stage):
    overall = Metrics()
    grouped = defaultdict(Metrics)
    by_phase = defaultdict(Metrics)
    by_case = defaultdict(Metrics)
    isolated = Metrics()
    isolated_by_family = defaultdict(Metrics)
    isolated_by_phase = defaultdict(Metrics)
    isolated_by_case = defaultdict(Metrics)
    for episode in _load_episodes(stage):
        task, profile = episode["task"], episode["profile"]
        config = _config(task, profile)
        calibration = None
        for frame in episode["frames"]:
            record, observation = read_sample(stage / episode["path"] / frame["file"])
            if (frame["event"], frame["step"]) != (record["event"], record["step"]):
                raise ValueError(f"清单与帧元数据不一致：{episode['path']}/{frame['file']}")
            if record["event"] == "reset":
                calibration = calibrate_episode(observation, config, profile)
            if calibration is None:
                raise ValueError(f"回合缺少开局标定帧：{episode['path']}")
            prediction = estimate(observation, config, calibration)
            scene = record["scene"]
            for group in (
                overall,
                grouped[family(task)],
                by_phase[frame["event"]],
                by_case[f"{task}@{profile}"],
            ):
                group.add(task, scene, prediction)
            # 逐字段替换诊断，仅盒 xy/yaw 取真值，槽估计仍读公开图像和本体观测。
            boxes = (scene["source"], *scene["targets"])
            matches = tuple(_labeled_rim(box["pose"]) for box in boxes)
            views = public_views(observation, calibration)
            source_slots, targets = estimate_inventory(views, config.cookie_transfer, matches)
            isolated.add_slots(scene, source_slots, targets)
            isolated_by_family[family(task)].add_slots(scene, source_slots, targets)
            isolated_by_phase[frame["event"]].add_slots(scene, source_slots, targets)
            isolated_by_case[f"{task}@{profile}"].add_slots(scene, source_slots, targets)
    return {
        "overall": overall.report(),
        "by_family": {key: metrics.report() for key, metrics in grouped.items()},
        "by_phase": {key: metrics.report() for key, metrics in by_phase.items()},
        "by_case": {key: metrics.report() for key, metrics in by_case.items()},
        "with_oracle_box_xy_yaw": {
            "overall": isolated.slot_report(),
            "by_family": {
                key: metrics.slot_report() for key, metrics in isolated_by_family.items()
            },
            "by_phase": {key: metrics.slot_report() for key, metrics in isolated_by_phase.items()},
            "by_case": {key: metrics.slot_report() for key, metrics in isolated_by_case.items()},
        },
    }


def _to_world(local, pose):
    return np.asarray(local) @ np.asarray(pose["rotation"]).T + pose["position_m"]


def _project_visible(points, cam, shape):
    uv = pixels(points, cam, shape)
    front = (points - cam[0]) @ np.asarray(cam[1])[2] < 0
    height, width = shape[:2]
    valid = front & np.all((uv >= 0) & (uv < [width, height]), axis=-1)
    return np.rint(uv[valid]).astype(int), valid


def _draw_rim(image, cam, box, template, origin_z):
    hx, hy = template.half_xy
    z = template.rim_z - origin_z
    corners = _to_world([[hx, hy, z], [-hx, hy, z], [-hx, -hy, z], [hx, -hy, z]], box["pose"])
    xy, valid = _project_visible(corners, cam, image.shape)
    if valid.all():
        cv2.polylines(image, [xy.astype(np.int32)], True, (255, 220, 0), 1, cv2.LINE_AA)


def _draw_points(image, cam, points, occupied):
    if not len(points):
        return
    xy, valid = _project_visible(np.asarray(points), cam, image.shape)
    for pixel, present in zip(xy, np.asarray(occupied)[valid], strict=True):
        color = (45, 230, 80) if present else (210, 100, 255)
        cv2.circle(image, tuple(pixel), 2, color, -1 if present else 1)


def render_audit(path, config):
    record, observation = read_sample(path)
    scene = record["scene"]
    source = scene["source"]
    half_z = scene["geometry"]["cookie_half_size_m"][2]
    source_top = scene["geometry"]["source_floor_z_m"] + 2 * half_z
    points = []
    occupied = []
    for slot in source["slots"]:
        pose = slot["cookie_pose"]
        points.append(
            _to_world([0.0, 0.0, half_z], pose)
            if pose is not None
            else _to_world([*slot["nominal_local_xy_m"], source_top], source["pose"])
        )
        occupied.append(pose is not None)
    target_points = [
        (
            [
                _to_world(
                    [
                        *slot["local_xy_m"],
                        scene["geometry"]["target_cookie_center_local_z_m"] + half_z,
                    ],
                    box["pose"],
                )
                for slot in box["slots"]
            ],
            [slot["occupancy"] == Presence.OCCUPIED for slot in box["slots"]],
        )
        for box in scene["targets"]
    ]
    box_templates = templates(config)
    panels = []
    for key in IMAGE_KEYS:
        name = key.split(".")[-1]
        pos, axes, fov = record["audit_cameras"][name]
        cam = np.array(pos), np.array(axes), fov
        image = observation[key].copy()
        _draw_rim(image, cam, source, box_templates[0], 0.0)
        _draw_points(image, cam, points, occupied)
        for box, template, (locations, presence) in zip(
            scene["targets"], box_templates[1:], target_points, strict=True
        ):
            # 用标称盒底高度计算局部盒沿高度，投影使用标注旋转和平移。
            origin_z = target_base_z(config.cookie_transfer)
            _draw_rim(image, cam, box, template, origin_z)
            _draw_points(image, cam, locations, presence)
        cv2.putText(image, name, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        panels.append(image)
    return np.hstack(panels)


def audit(stage, output):
    output.mkdir(parents=True, exist_ok=True)
    interesting = {
        "2x5@basic",
        "2x5@advanced",
        "two-boxes@basic",
        "rotated-target@basic",
        "2x10@basic",
        "2x10-tilted@basic",
        "variable-prefill@basic",
    }
    saved = []
    for episode in _load_episodes(stage):
        task, profile = episode["task"], episode["profile"]
        case = f"{task}@{profile}"
        if case not in interesting:
            continue
        interesting.remove(case)
        config = _config(task, profile)
        seen_events = set()
        for frame in episode["frames"]:
            event = frame["event"]
            if event in seen_events:
                continue
            seen_events.add(event)
            source = stage / episode["path"] / frame["file"]
            image = render_audit(source, config)
            name = f"{episode['path']}-{event}-{frame['step']}.png"
            if not cv2.imwrite(str(output / name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError(f"无法保存对齐检查图：{output / name}")
            saved.append(name)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path, help="含 manifest.json 的阶段目录")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="逐字段指标 JSON")
    group.add_argument("--overlays", type=Path, help="真值投影检查图目录")
    args = parser.parse_args()
    if args.overlays:
        print(json.dumps(audit(args.stage, args.overlays), ensure_ascii=False))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(evaluate(args.stage), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
