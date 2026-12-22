"""下降前用左腕图在当前盒位姿附近估计 XY 平移。"""

import cv2
import numpy as np
from a3_dual_arm_sim.contracts import EEF_POSE, LEFT_WRIST_IMAGE

from aiagentproject.rgb_calibration import calibrate_wrist, wrist_camera
from aiagentproject.rgb_geometry import camera, pixels
from aiagentproject.state_machine.scene_state import Observation, Pose, Vector

MAX_SHIFT_M = 0.008
_STEP_M = 0.0005
_SHIFTS_M = np.arange(-16, 17) * _STEP_M
_DEADBAND_M = 0.00125
# 标称支架用同样的指垫检测和标定拟合得到的固定偏差。
_NOMINAL_PAD_FIT = np.array([0.0, 0.237, 0.169, 0.236, 0.0, 0.0, -0.214])


def _wrist_observation(observation: Observation):
    image = observation.get(LEFT_WRIST_IMAGE)
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 4
    ):
        return None
    try:
        eef = np.asarray(observation.get(EEF_POSE, ()), dtype=float)
    except (ValueError, TypeError):
        return None
    if (
        eef.shape != (14,)
        or not np.isfinite(eef[:7]).all()
        or not np.isclose(np.linalg.norm(eef[3:7]), 1, atol=0.01)
    ):
        return None
    return image, eef[:7]


def estimate_wrist_calibration(observation: Observation) -> Vector | None:
    """从开局公开图像里的指垫角点估计腕相机安装偏差。"""
    wrist = _wrist_observation(observation)
    if wrist is None:
        return None
    image, eef = wrist
    fit = calibrate_wrist(image, eef)
    return fit - _NOMINAL_PAD_FIT if fit.any() else None


def _wrist_view(observation: Observation, calibration: Vector | None):
    wrist = _wrist_observation(observation)
    if wrist is None:
        return None
    image, eef = wrist
    cam = camera("left", eef) if calibration is None else wrist_camera(eef, calibration)
    return image, cam


def _sample(view, points):
    image, cam = view
    uv = pixels(points, cam, image.shape)
    u, v = uv.reshape(-1, uv.shape[-2], 2).transpose(2, 0, 1)
    height, width = image.shape[:2]
    visible = (
        (uv[..., 0] >= 1)
        & (uv[..., 0] <= width - 2)
        & (uv[..., 1] >= 1)
        & (uv[..., 1] <= height - 2)
        & ((points - cam[0]) @ cam[1][2] < 0)
    )
    rgb = cv2.remap(image, u, v, cv2.INTER_LINEAR).reshape(*points.shape[:-1], 3)
    return rgb.astype(np.float32), visible


def _rim_edge(view, rim: Pose, half_size, thickness: float, axis: int, side: int):
    along = 1 - axis
    tangent = np.linspace(-0.73, 0.73, 31) * half_size[along]
    bands = thickness * np.array([-1.20, -0.80, 0, 0.80, 1.20])
    local = np.zeros((len(_SHIFTS_M), len(bands), len(tangent), 3))
    local[..., along] = tangent
    local[..., axis] = side * (half_size[axis] + bands[:, None]) + _SHIFTS_M[:, None, None]
    samples, visible = _sample(view, rim.position_m + local @ rim.rotation.T)
    red, _, blue = np.moveaxis(samples, -1, 0)
    neutral = np.clip((blue - red + 7) / 14, 0, 1)
    signal = neutral * np.clip((blue - 55) / 135, 0, 1)
    contrast = signal[:, 1:4].mean(axis=1) - (0.35 * signal[:, 0] + 0.65 * signal[:, 4])
    # 每个候选使用同一段可见边，避免从视野边缘进出的像素制造峰值。
    common = visible.all(axis=(0, 1))
    if common.sum() < 10:
        return None
    contrast = contrast[:, common]
    score = np.median(contrast, axis=1)
    peak = int(score.argmax())
    if peak in (0, len(score) - 1) or score[peak] < 0.10 or np.ptp(score) < 0.07:
        return None
    plateau = np.flatnonzero(score >= score[peak] - 0.025)
    if np.ptp(plateau) > 5:
        return None
    return float(_SHIFTS_M[plateau].mean()), float(score[peak])


def _rim_offset(
    view, rim: Pose, half_size, thickness: float, *, outward_x: float = 0.0
) -> Vector:
    offsets = np.full(2, np.nan)
    for axis in range(2):
        candidates = [
            edge
            for side in (-1, 1)
            if (edge := _rim_edge(view, rim, half_size, thickness, axis, side)) is not None
        ]
        if len(candidates) == 2 and abs(candidates[0][0] - candidates[1][0]) <= 0.0025:
            offsets[axis] = np.mean([shift for shift, _ in candidates])
        elif len(candidates) == 1 and candidates[0][1] >= 0.18:
            shift = candidates[0][0]
            # 单条盒沿有内外棱歧义。大幅移向近侧外壁需另一条沿印证。
            if axis != 0 or outward_x * shift <= 0.0025:
                offsets[axis] = shift
    return offsets


def _source_seam_offset(view, centers, along, across, anchor_m: float) -> float | None:
    if len(centers) < 2:
        return None
    # 源列周期约 8.8 mm。仅在锚点附近找选中饼干的亮脊和两侧暗缝。
    shifts = anchor_m + np.arange(-6, 7) * _STEP_M
    offsets = shifts[:, None] + np.array([-0.0037, 0.0, 0.0037])
    strips = np.linspace(-0.014, 0.014, 15)
    points = (
        centers[None, None, :, None, :]
        + offsets[:, :, None, None, None] * along
        + strips[None, None, None, :, None] * across
    )
    rgb, visible = _sample(view, points.reshape(len(shifts), -1, len(strips), 3))
    if not visible.all():
        return None
    luminance = rgb.max(axis=-1).reshape(len(shifts), 3, len(centers), -1)
    ridge = luminance[:, 1] - (luminance[:, 0] + luminance[:, 2]) / 2
    score = np.median(ridge, axis=(1, 2))
    peak = int(score.argmax())
    if peak in (0, len(score) - 1) or score[peak] < 8 or np.ptp(score) < 6:
        return None
    return float(shifts[peak])


def _bounded_xy(local, rotation) -> Vector:
    local = np.nan_to_num(local, nan=0.0)
    local[np.abs(local) < _DEADBAND_M] = 0.0
    shift = rotation[:, :2] @ local
    shift[2] = 0.0
    return shift if np.linalg.norm(shift) <= MAX_SHIFT_M else np.zeros(3)


def refine_source_column(
    observation: Observation,
    rim: Pose,
    cookie_tops_m: Vector,
    half_size_m: tuple[float, float],
    wall_thickness_m: float,
    *,
    wrist_calibration: Vector | None = None,
) -> Vector:
    """估计抓取路点应随源列平移的世界系向量，单位为米。"""
    view = _wrist_view(observation, wrist_calibration)
    if view is None:
        return np.zeros(3)
    local = _rim_offset(view, rim, half_size_m, wall_thickness_m)
    x, y = np.nan_to_num(local, nan=0.0)
    across, along = rim.rotation[:, :2].T
    seams = _source_seam_offset(view, cookie_tops_m + x * across, along, across, y)
    # 盒沿不可见时近半节距仍有歧义，只接受很靠近名义槽位的亮脊。
    seam_limit = 0.0025 if np.isnan(local[1]) else 0.0015
    if seams is not None and abs(seams) <= MAX_SHIFT_M and abs(seams - y) <= seam_limit:
        local[1] = seams
    return _bounded_xy(local, rim.rotation)


def refine_target_slot(
    observation: Observation,
    rim: Pose,
    half_size_m: tuple[float, float],
    wall_thickness_m: float,
    *,
    wrist_calibration: Vector | None = None,
    slot_x_m: float = 0.0,
) -> Vector:
    """从当前目标盒的边沿估计放置路点的世界系 XY 偏差。"""
    view = _wrist_view(observation, wrist_calibration)
    if view is None:
        return np.zeros(3)
    local = _rim_offset(
        view, rim, half_size_m, wall_thickness_m, outward_x=float(np.sign(slot_x_m))
    )
    return _bounded_xy(local, rim.rotation)
