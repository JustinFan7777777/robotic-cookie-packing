"""使用公开 RGB、本体观测与候选盒标称尺寸的经典视觉基线。"""

from dataclasses import dataclass

import cv2
import numpy as np
from a3_dual_arm_sim.contracts import EEF_POSE, FRONT_IMAGE, LEFT_WRIST_IMAGE, RIGHT_WRIST_IMAGE

from aiagentproject.rgb_calibration import calibrate_wrist, wrist_camera
from aiagentproject.rgb_geometry import camera, colored, pixels, plane
from aiagentproject.state_machine.scene_state import Presence, TiltClass, classify_tilt


@dataclass(frozen=True)
class BoxTemplate:
    center_xy: tuple[float, float]
    half_xy: tuple[float, float]
    rim_z: float
    wall_thickness: float
    search_m: float
    yaw_deg: tuple[float, float]


@dataclass(frozen=True)
class RimMatch:
    xy: np.ndarray
    yaw: float
    score: float


@dataclass(frozen=True)
class EpisodeCalibration:
    wrist: np.ndarray
    front_camera: tuple
    source: RimMatch | None = None
    target: RimMatch | None = None
    target_front: RimMatch | None = None


def rotate_xy(points, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(points) @ np.array([[c, s], [-s, c]])


def _rim_signal(rgb):
    image = rgb.astype(np.float32)
    neutral = np.clip((image[..., 2] - image[..., 0] + 7) / 14, 0, 1)
    brightness = np.clip((image[..., 0] - 70) / 105, 0, 1)
    return neutral * brightness


def _match_rim(image, cam, template, center, margin_m, angles_deg, scale):
    radius = np.hypot(*template.half_xy) + template.wall_thickness + 0.010
    size = int(np.ceil(radius / scale))
    margin = int(np.ceil(margin_m / scale))
    signal = _rim_signal(plane(image, cam, center, template.rim_z, (size + margin,) * 2, scale))
    yy, xx = np.mgrid[-size : size + 1, -size : size + 1] * scale
    points = np.stack((xx, yy), axis=-1)
    best = RimMatch(np.asarray(center), 0.0, -np.inf)
    for yaw in np.deg2rad(angles_deg):
        distance = np.max(abs(rotate_xy(points, -yaw)) - template.half_xy, axis=-1)
        wall = (abs(distance) <= template.wall_thickness * 0.8).astype(np.float32)
        outside = (distance >= template.wall_thickness + 0.001) & (
            distance <= template.wall_thickness + 0.008
        )
        inside = (distance <= -template.wall_thickness - 0.001) & (
            distance >= -template.wall_thickness - 0.008
        )
        kernel = wall / wall.sum() - 0.65 * outside / outside.sum() - 0.35 * inside / inside.sum()
        response = cv2.matchTemplate(signal, kernel.astype(np.float32), cv2.TM_CCORR)
        _, score, _, origin = cv2.minMaxLoc(response)
        if score > best.score:
            best = RimMatch(center + (np.array(origin) - margin) * scale, yaw, score)
    return best


def locate_rim(image, cam, template):
    lower, upper = template.yaw_deg
    angles = np.linspace(lower, upper, int(np.ceil((upper - lower) / 4)) + 1)
    coarse = _match_rim(
        image, cam, template, np.asarray(template.center_xy), template.search_m, angles, 0.002
    )
    angle = np.rad2deg(coarse.yaw)
    fine_angles = np.arange(max(lower, angle - 4), min(upper, angle + 4) + 0.001, 0.5)
    return _match_rim(image, cam, template, coarse.xy, 0.004, fine_angles, 0.001)


def templates(config):
    scene = config.cookie_transfer
    source = BoxTemplate(
        scene.source_bin_center_m,
        scene.source_bin_half_size_m,
        scene.source_wall_base_z_m + scene.source_bin_wall_height_m,
        scene.bin_wall_thickness_m,
        0.045,
        (0.0, 0.0),
    )
    x, y, _ = scene.target_bin_world_position_m
    z = target_base_z(scene)
    rotated = x < 0.03
    spare = scene.spare_target_bin_world_position_m
    target = BoxTemplate(
        (x, y),
        scene.target_bin_half_size_m,
        z + scene.target_bin_wall_height_m,
        scene.bin_wall_thickness_m,
        0.043 if spare else 0.055,
        (-90.0, 90.0) if rotated else (-25.0, 25.0),
    )
    if spare is None:
        return (source, target)
    sx, sy, _ = spare
    return (
        source,
        target,
        BoxTemplate(
            (sx, sy),
            scene.target_bin_half_size_m,
            z + scene.target_bin_wall_height_m,
            scene.bin_wall_thickness_m,
            0.043,
            (-25.0, 25.0),
        ),
    )


def target_base_z(scene):
    # 目标盒是自由体。盒底落到公称台面后再计算盒沿和饼干顶面的世界高度。
    return scene.source_wall_base_z_m - scene.target_floor_z_m + scene.bin_wall_thickness_m / 2


def public_views(observation, wrist_calibration):
    pose = observation[EEF_POSE]
    front = camera("front")
    if isinstance(wrist_calibration, EpisodeCalibration):
        front = wrist_calibration.front_camera
        wrist_calibration = wrist_calibration.wrist
    return (
        (observation[FRONT_IMAGE], front),
        (observation[LEFT_WRIST_IMAGE], wrist_camera(np.asarray(pose[:7]), wrist_calibration)),
        (observation[RIGHT_WRIST_IMAGE], camera("right", np.asarray(pose[7:]))),
    )


def reset_calibration(observation, profile):
    # 冻结 RGB 的名义相机与课程默认支架相符。指垫检测失败时函数回退到名义值。
    if profile == "basic":
        return np.zeros(7)
    return calibrate_wrist(observation[LEFT_WRIST_IMAGE], np.asarray(observation[EEF_POSE][:7]))


def _align_front(cam, front_matches, wrist_matches, reference_z):
    front_delta = front_matches[1].xy - front_matches[0].xy
    wrist_delta = wrist_matches[1].xy - wrist_matches[0].xy
    scale = np.linalg.norm(wrist_delta) / np.linalg.norm(front_delta)
    yaw = np.arctan2(wrist_delta[1], wrist_delta[0]) - np.arctan2(front_delta[1], front_delta[0])
    pos, axes, fov = cam
    xy = wrist_matches[0].xy + scale * rotate_xy(pos[:2] - front_matches[0].xy, yaw)
    z = reference_z + scale * (pos[2] - reference_z)
    axes = np.column_stack((rotate_xy(axes[:, :2], yaw), axes[:, 2]))
    return np.array([*xy, z]), axes, fov


def calibrate_episode(observation, config, profile):
    wrist = reset_calibration(observation, profile)
    front = camera("front")
    box_templates = templates(config)
    if profile == "basic" or len(box_templates) != 2:
        return EpisodeCalibration(wrist, front)

    views = public_views(observation, wrist)
    source_template, target_template = box_templates
    front_image, _ = views[0]
    wrist_image, wrist_cam = views[1]
    front_source = locate_rim(front_image, front, source_template)
    front_target = locate_rim(front_image, front, target_template)
    source = locate_rim(wrist_image, wrist_cam, source_template)
    if source.score < 0.20:
        return EpisodeCalibration(wrist, front)

    # 两个盒在正面图中共享大部分投影偏移。以腕图源盒为锚，引导目标盒
    # 匹配避开 2×10 腕视边缘附近的同色伪峰。
    target_hint = source.xy + front_target.xy - front_source.xy
    target = _match_rim(
        wrist_image, wrist_cam, target_template, target_hint, 0.018, np.arange(-8, 8.1, 0.5), 0.001
    )
    if target.score <= 0.26:
        return EpisodeCalibration(wrist, front, source)

    aligned = _align_front(
        front, (front_source, front_target), (source, target), source_template.rim_z
    )
    target_front = locate_rim(front_image, aligned, target_template)
    return EpisodeCalibration(wrist, aligned, source, target, target_front)


def source_grid(scene):
    coordinates = np.asarray(scene.cookie_source_positions_m)
    columns = np.unique(coordinates[:, 0])
    grid = {}
    for column, x in enumerate(columns):
        ys = np.sort(coordinates[coordinates[:, 0] == x, 1])
        for row, y in enumerate(ys):
            grid[(column, row)] = np.array([x, y]) - scene.source_bin_center_m
    return grid


def target_grid(scene):
    return {(index % 2, index // 2): loc for index, loc in enumerate(scene.target_slots_local_m)}


def ridge_scores(intensity, spacing=1):
    """沿盒局部 Y 比较每条亮脊和两侧暗缝，中间轴可以属于任意列/行。"""
    return (
        intensity[..., spacing:-spacing]
        - (intensity[..., : -2 * spacing] + intensity[..., 2 * spacing :]) / 2
    )


def _row_evidence(image, cam, rim, xy, top_z, pitch):
    # 沿饼干长边聚合，每个名义槽在半槽距内独立找脊，缺口不会改变后续行号。
    offsets = np.linspace(-0.49, 0.49, 13) * pitch
    xx, yy = np.meshgrid(np.linspace(-0.013, 0.013, 13), offsets)
    local = np.stack((xx, yy), axis=-1)[None, ...] + xy[:, None, None, :]
    world = rotate_xy(local, rim.yaw) + rim.xy
    points = np.concatenate((world, np.full((*world.shape[:-1], 1), top_z)), axis=-1)
    uv = pixels(points, cam, image.shape)
    u, v = uv[..., 0], uv[..., 1]
    height, width = image.shape[:2]
    in_front = (points - cam[0]) @ cam[1][2] < 0
    visible = (in_front & (u >= 1) & (u < width - 1) & (v >= 1) & (v < height - 1)).mean(
        axis=(1, 2)
    )
    # 投影到像素的每槽 Y 节距用于选择能分辨相邻槽的相机。
    pitch_px = np.linalg.norm(uv[:, -1, 6] - uv[:, 0, 6], axis=-1)
    sample = cv2.remap(image, u.reshape(-1, 13), v.reshape(-1, 13), cv2.INTER_LINEAR)
    shape = (len(xy), *xx.shape)
    chroma = colored(sample).reshape(shape).mean(axis=-1)
    luminance = sample.max(axis=-1).reshape(shape).mean(axis=-1)
    # 锁定槽号后，用较宽暗缝区间评分。边缘候选复用邻近能测到暗缝的样本。
    ridge = np.pad(ridge_scores(luminance, 3), ((0, 0), (2, 2)), mode="edge")
    weighted = ridge + 8 * chroma[:, 1:-1]
    weighted -= 2 * np.abs(offsets[1:-1]) / (pitch / 2)
    best = np.argmax(weighted, axis=1)
    ridge_at_best = ridge[np.arange(len(xy)), best]
    return visible * pitch_px, chroma[:, 1:-1].max(axis=1), offsets[best + 1], ridge_at_best


def slot_estimates(views, rim, grid, *, top_z, pitch, cookie_height=None):
    keys = tuple(grid)
    xy = np.array([grid[key] for key in keys])
    evidence = np.stack([_row_evidence(image, cam, rim, xy, top_z, pitch) for image, cam in views])
    # 权重 0 对应完全不可见。亚像素槽位无法单独辨别。
    indices = evidence[:, 0].argmax(axis=0)
    quality, chroma, displacement, ridge = evidence[indices, :, np.arange(len(keys))].T
    results = {}
    for i, key in enumerate(keys):
        presence, tilt = Presence.UNKNOWN, TiltClass.UNKNOWN
        if quality[i] >= 1.2:
            if chroma[i] >= 0.48 or (chroma[i] >= 0.25 and ridge[i] >= 10):
                presence = Presence.OCCUPIED
            elif chroma[i] <= 0.20:
                presence = Presence.EMPTY
        if cookie_height and presence == Presence.OCCUPIED and ridge[i] >= 3:
            # 顶脊相对于名义块中心的偏移只是一种单视图倾角近似。
            tilt = classify_tilt(float(np.arctan2(abs(displacement[i]), cookie_height / 2)))
        results[key] = (presence, tilt)
    return results


def _locate_from_views(views, template):
    front_image, front_cam = views[0]
    front = locate_rim(front_image, front_cam, template)
    # 腕视仅细化正面候选，局部只看到一条边时仍保留正面定位。
    for image, cam in views[1:]:
        corners = (
            rotate_xy(
                np.asarray(template.half_xy) * np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]),
                front.yaw,
            )
            + front.xy
        )
        uv = pixels(np.column_stack((corners, np.full(4, template.rim_z))), cam, image.shape)
        h, w = image.shape[:2]
        if np.all((uv > 5) & (uv < [w - 6, h - 6])):
            angle = np.rad2deg(front.yaw)
            angles = np.arange(
                max(template.yaw_deg[0], angle - 4),
                min(template.yaw_deg[1], angle + 4) + 0.001,
                0.5,
            )
            candidate = _match_rim(image, cam, template, front.xy, 0.010, angles, 0.001)
            if candidate.score > max(0.16, front.score):
                return candidate
    return front


def _pitch(grid):
    rows = sorted({xy[1] for xy in grid.values()})
    return float(np.min(np.diff(rows)))


def estimate_matches(views, config, wrist_calibration):
    box_templates = templates(config)
    if not isinstance(wrist_calibration, EpisodeCalibration) or wrist_calibration.source is None:
        return tuple(_locate_from_views(views, box) for box in box_templates)

    target = _locate_from_views(views[:1], box_templates[1])
    start = wrist_calibration.target
    start_front = wrist_calibration.target_front
    if start is not None and start_front is not None:
        # 手腕移开后近端匹配不再可靠，用校正正面视图追踪开局后的位移。
        target = RimMatch(
            start.xy + target.xy - start_front.xy,
            start.yaw + target.yaw - start_front.yaw,
            min(start.score, target.score),
        )
    return wrist_calibration.source, target


def estimate(observation, config, wrist_calibration):
    views = public_views(observation, wrist_calibration)
    matches = estimate_matches(views, config, wrist_calibration)
    source_slots, targets = estimate_inventory(views, config.cookie_transfer, matches)
    return matches, source_slots, targets


def estimate_inventory(views, scene, matches):
    """由公开相机视图和给定盒位姿估计各槽，用于测量盒位姿误差的影响。"""
    source, target = source_grid(scene), target_grid(scene)
    cookie_height = 2 * scene.cookie_half_size_m[2]
    base = scene.bin_wall_thickness_m / 2 + cookie_height
    source_slots = slot_estimates(
        views,
        matches[0],
        source,
        top_z=scene.source_floor_z_m + base,
        pitch=_pitch(source),
        cookie_height=cookie_height,
    )
    top_z = target_base_z(scene) + scene.target_floor_z_m + base
    targets = [
        slot_estimates(views, pose, target, top_z=top_z, pitch=_pitch(target))
        for pose in matches[1:]
    ]
    return source_slots, targets
