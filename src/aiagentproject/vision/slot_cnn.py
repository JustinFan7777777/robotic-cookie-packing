"""用按种子隔离的多视角槽位裁剪训练和评估库存分类器。"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from aiagentproject.rgb_geometry import pixels
from aiagentproject.state_machine.scene_state import Presence, TiltClass

from .collect import read_sample
from .estimators import (
    calibrate_episode,
    estimate_inventory,
    estimate_matches,
    public_views,
    rotate_xy,
    source_grid,
    target_base_z,
    target_grid,
)
from .evaluate import Metrics, _config, _labeled_rim, _load_episodes

LABELS = ("empty", "pickable", "excluded", "target_empty", "target_occupied")
SOURCE_PREDICTIONS = (
    (Presence.EMPTY, TiltClass.UNKNOWN),
    (Presence.OCCUPIED, TiltClass.UPRIGHT),
    (Presence.OCCUPIED, TiltClass.EXCLUDED),
)


def slot_crops(views, rim, centers, *, pitch, floor, cookie_half_height, margin=1.5):
    """在槽局部长轴和窄轴上取定长裁剪，分别保留中部和顶部视图。"""
    centers = np.asarray(centers)
    x, y = np.meshgrid(np.linspace(-0.028, 0.028, 24), np.linspace(-margin, margin, 16) * pitch)
    local = np.stack((x, y), axis=-1)[None] + centers[:, None, None]
    xy = rotate_xy(local, rim.yaw) + rim.xy
    patches = []
    for image, camera in views:
        for height in (floor + cookie_half_height, floor + 2 * cookie_half_height):
            points = np.concatenate((xy, np.full((*xy.shape[:-1], 1), height)), axis=-1)
            uv = pixels(points, camera, image.shape)
            crop = cv2.remap(
                image, uv[..., 0].reshape(-1, 24), uv[..., 1].reshape(-1, 24), cv2.INTER_LINEAR
            )
            patches.append(crop.reshape(len(centers), 16, 24, 3))
    return np.ascontiguousarray(np.concatenate(patches, axis=-1).transpose(0, 3, 1, 2))


def _crop_frame(views, matches, geometry, *, course=False):
    source_xy = np.array(list(source_grid(geometry).values()))
    target_xy = np.array(list(target_grid(geometry).values()))
    source_z = geometry.source_floor_z_m + geometry.bin_wall_thickness_m / 2
    target_z = (
        target_base_z(geometry) + geometry.target_floor_z_m + geometry.bin_wall_thickness_m / 2
    )
    crops = []
    for index, match in enumerate(matches):
        xy = source_xy if index == 0 else target_xy
        pitch = np.diff(np.unique(xy[:, 1])).min()
        crops.append(
            slot_crops(
                views,
                match,
                xy,
                pitch=pitch,
                floor=source_z if index == 0 else target_z,
                cookie_half_height=geometry.cookie_half_size_m[2],
                margin=2.0 if course and index > 0 else 1.5,
            )
        )
    return np.concatenate(crops)


def _labels(scene):
    source = [
        0
        if slot["presence"] == Presence.EMPTY
        else 2
        if slot["tilt_class"] == TiltClass.EXCLUDED
        else 1
        for slot in scene["source"]["slots"]
    ]
    targets = [
        3 if slot["occupancy"] == Presence.EMPTY else 4
        for box in scene["targets"]
        for slot in box["slots"]
    ]
    return np.asarray(source + targets, dtype=np.int64)


def split_episodes(stages):
    """每个数据阶段、任务和难度按固定种子顺序留出约 1/3。"""
    grouped = defaultdict(list)
    seeds = set()
    for stage in stages:
        for episode in _load_episodes(stage):
            seed = episode["seed"]
            if seed in seeds:
                raise ValueError(f"输入数据的种子重复：{seed}")
            seeds.add(seed)
            grouped[stage, episode["task"], episode["profile"]].append((seed, stage, episode))
    train, held_out = [], []
    for episodes in grouped.values():
        for index, entry in enumerate(sorted(episodes)):
            (held_out if index % 3 == 2 else train).append(entry)
    if not train or not held_out:
        raise ValueError("需要互斥的训练和评估回合")
    return train, held_out


def _is_fallen(episode):
    return episode.get("tilt_level") == "fallen"


def episode_frames(entry):
    _, stage, episode = entry
    config = _config(episode["task"], episode["profile"])
    for frame in episode["frames"]:
        record, obs = read_sample(stage / episode["path"] / frame["file"])
        if record["event"] == "reset":
            calibration = calibrate_episode(obs, config, episode["profile"])
        yield record, obs, config, calibration


def train_dataset(entries, *, course=False, reset_target_repeat=4):
    patches, labels = [], []
    for entry in entries:
        if course and _is_fallen(entry[2]):
            continue
        for record, obs, config, calibration in episode_frames(entry):
            scene = record["scene"]
            matches = tuple(_labeled_rim(b["pose"]) for b in (scene["source"], *scene["targets"]))
            views = public_views(obs, calibration)
            truth = _labels(scene)
            if not course:
                patches.append(_crop_frame(views, matches, config.cookie_transfer))
                labels.append(truth)
                continue
            observed = estimate_matches(views, config, calibration)
            keep = truth != 2
            source_count = len(scene["source"]["slots"])
            has_prefilled_target = record["event"] == "reset" and any(
                slot["occupancy"] == Presence.OCCUPIED
                for box in scene["targets"]
                for slot in box["slots"]
            )
            for poses in (matches, observed):
                frame_patches = _crop_frame(views, poses, config.cookie_transfer, course=True)
                patches.append(frame_patches[keep])
                labels.append(truth[keep])
                if has_prefilled_target and reset_target_repeat > 1:
                    # 仅对含预填占槽的开局帧重复目标槽（含空与占），补足开局预填分布。
                    target_patches = frame_patches[source_count:]
                    target_labels = truth[source_count:]
                    for _ in range(reset_target_repeat - 1):
                        patches.append(target_patches)
                        labels.append(target_labels)
    return TensorDataset(
        torch.from_numpy(np.concatenate(patches)), torch.from_numpy(np.concatenate(labels))
    )


def model():
    return nn.Sequential(
        nn.Conv2d(18, 24, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 48, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((2, 3)),
        nn.Flatten(),
        nn.Linear(48 * 2 * 3, len(LABELS)),
    )


def _input(crops, *, course):
    batch = crops.float() / 255
    if not course:
        return batch
    views = batch.unflatten(1, (6, 3))
    bright, dark = views.amax(dim=2), views.amin(dim=2)
    return torch.stack((bright, dark, bright - dark), dim=2).flatten(1, 2)


def load_predictor(checkpoint, device):
    weights = torch.load(checkpoint, map_location=device, weights_only=True)
    net = model().to(device).eval()
    exclusion = None
    if "excluded" in weights:
        exclusion = model().to(device).eval()
        exclusion.load_state_dict(weights["excluded"])
        weights = weights["inventory"]
    net.load_state_dict(weights)
    return net, exclusion


@torch.inference_mode()
def predict_labels_and_target_probs(net, views, matches, geometry, device, exclusion=None):
    """返回逐槽预测标签及每个目标槽位的占用概率。"""
    course = exclusion is not None
    patches = _crop_frame(views, matches, geometry, course=course)
    logits = net(_input(torch.as_tensor(patches, device=device), course=course))
    count = len(source_grid(geometry))
    if course:
        source = logits[:count, :2].argmax(1)
        legacy = _crop_frame(views, matches[:1], geometry)
        legacy_scores = exclusion(_input(torch.as_tensor(legacy, device=device), course=False))
        source[legacy_scores[:, :3].argmax(1) == 2] = 2
    else:
        source = logits[:count, :3].argmax(1)
    target_logits = logits[count:, 3:]
    target_labels = target_logits.argmax(1) + 3
    target_probs = torch.softmax(target_logits, dim=1)[:, 1].tolist()
    return torch.cat((source, target_labels)).tolist(), target_probs


@torch.inference_mode()
def predict_labels(net, views, matches, geometry, device, exclusion=None):
    return predict_labels_and_target_probs(net, views, matches, geometry, device, exclusion)[0]


def _slot_predictions(labels, scene):
    count = len(scene["source"]["slots"])
    src, dst = labels[:count], labels[count:]
    source = {
        tuple(slot["key"]): SOURCE_PREDICTIONS[label]
        for slot, label in zip(scene["source"]["slots"], src, strict=True)
    }
    targets = []
    offset = 0
    for box in scene["targets"]:
        predictions = {}
        for slot in box["slots"]:
            presence = Presence.OCCUPIED if dst[offset] == 4 else Presence.EMPTY
            predictions[tuple(slot["key"])] = (presence, TiltClass.UNKNOWN)
            offset += 1
        targets.append(predictions)
    return source, targets


@torch.inference_mode()
def evaluate_model(net, entries, device, exclusion=None):
    net.eval()
    grouped = defaultdict(Metrics)
    for entry in entries:
        _, _, episode = entry
        case = f"{episode['task']}@{episode['profile']}"
        origin = (
            "fallen"
            if _is_fallen(episode)
            else "prefill_reset"
            if episode.get("reset_only")
            else "course"
        )
        for record, obs, config, calibration in episode_frames(entry):
            scene = record["scene"]
            views = public_views(obs, calibration)
            truth = tuple(_labeled_rim(b["pose"]) for b in (scene["source"], *scene["targets"]))
            matches = (
                ("oracle_crop", truth),
                ("estimated_crop", estimate_matches(views, config, calibration)),
            )
            for track, poses in matches:
                labels = predict_labels(
                    net, views, poses, config.cookie_transfer, device, exclusion
                )
                cnn = _slot_predictions(labels, scene)
                classic = estimate_inventory(views, config.cookie_transfer, poses)
                phase = record["event"]
                for method, prediction in ((track, cnn), (f"classic_{track}", classic)):
                    for key in (
                        (method, "overall", "all"),
                        (method, "by_phase", phase),
                        (method, "by_case", case),
                        (method, "by_origin_phase", f"{origin}/{phase}"),
                    ):
                        grouped[key].add_slots(scene, *prediction)
    reports = {}
    for (track, grouping, key), metrics in grouped.items():
        reports.setdefault(track, {}).setdefault(grouping, {})[key] = metrics.slot_report()
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", default=14, type=int)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--course", type=Path, help="用指定首轮权重冻结排除分支，训练课程库存")
    parser.add_argument("--reset-target-repeat", default=4, type=int, help="含占槽开局目标槽重复倍数")
    parser.add_argument("--ref-eval-seeds", type=Path, help="附加评估该 JSON 中完全相同的 eval_seeds")
    args = parser.parse_args()
    if args.epochs < 1 or args.reset_target_repeat < 1 or (
        args.max_updates is not None and args.max_updates < 1
    ):
        parser.error("训练轮数、开局重复倍数和更新步数必须为正")

    torch.set_num_threads(1)
    torch.manual_seed(20261203)
    device = torch.device("cuda:0")
    print(torch.cuda.get_device_name(device), flush=True)
    train, held_out = split_episodes(args.stages)
    course = args.course is not None
    exclusion = load_predictor(args.course, device)[0] if course else None
    if course:
        train = [entry for entry in train if not _is_fallen(entry[2])]
        held_out = [entry for entry in held_out if not _is_fallen(entry[2])]
    dataset = train_dataset(train, course=course, reset_target_repeat=args.reset_target_repeat)
    counts = dataset.tensors[1].bincount(minlength=len(LABELS))
    print(f"labels={dict(zip(LABELS, counts.tolist(), strict=True))}", flush=True)
    weight = counts.clamp_min(1).float().rsqrt()
    if course:
        weight[1] *= 1.5
        weight[4] *= 1.25
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(device))
    loader = DataLoader(dataset, batch_size=256, shuffle=True)
    net = model().to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=0.001)
    history = []
    updates = 0
    for epoch in range(args.epochs):
        total = torch.zeros((), device=device)
        for index, (batch, labels) in enumerate(loader, start=1):
            optim.zero_grad()
            inputs = _input(batch.to(device), course=course)
            if course:
                # 同一槽的各视角共享曝光扰动，保留相对视角证据。
                gain = torch.empty((len(inputs), 1, 1, 1), device=device).uniform_(0.65, 1.35)
                inputs = (inputs * gain).clamp_max(1)
            loss = loss_fn(net(inputs), labels.to(device))
            loss.backward()
            optim.step()
            total += loss.detach()
            updates += 1
            if updates == args.max_updates:
                break
        history.append(float(total / index))
        print(f"epoch={epoch + 1} updates={updates} loss={history[-1]:.6f}", flush=True)
        if updates == args.max_updates:
            break

    reports = evaluate_model(net, held_out, device, exclusion)
    if course:
        pilot = evaluate_model(exclusion, held_out, device)
        reports["pilot_estimated_crop"] = pilot["estimated_crop"]
    ref_eval = {}
    if args.ref_eval_seeds is not None:
        ref_seeds = set(
            json.loads(args.ref_eval_seeds.read_text(encoding="utf-8"))["eval_seeds"]
        )
        train_seed_set = {row[0] for row in train}
        eval_seed_set = {row[0] for row in held_out}
        if not ref_seeds.isdisjoint(train_seed_set):
            raise ValueError(f"参考留出种子与训练集重叠：{sorted(ref_seeds & train_seed_set)}")
        if not ref_seeds.issubset(eval_seed_set):
            raise ValueError(f"参考留出种子未完全包含于评估集：{sorted(ref_seeds - eval_seed_set)}")
        ref_entries = [entry for entry in held_out if entry[0] in ref_seeds]
        ref_reports = evaluate_model(net, ref_entries, device, exclusion)
        if course:
            ref_reports["pilot_estimated_crop"] = evaluate_model(
                exclusion, ref_entries, device
            )["estimated_crop"]
        ref_eval = {"ref_eval": ref_reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    weights = net.state_dict()
    if course:
        weights = {"inventory": weights, "excluded": exclusion.state_dict()}
    torch.save(weights, args.model)
    args.output.write_text(
        json.dumps(
            {
                "train_seeds": sorted(row[0] for row in train),
                "eval_seeds": sorted(row[0] for row in held_out),
                "training_counts": dict(zip(LABELS, counts.tolist(), strict=True)),
                "updates": updates,
                "loss": history,
                **reports,
                **ref_eval,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
