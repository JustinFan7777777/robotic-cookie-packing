"""在名义相机标定下把现场 RGB 重采样到已知高度的工作平面。"""

import cv2
import mujoco
import numpy as np

CANONICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
PITCH = 0.0088333333
TOP = 0.781
RIM = 0.776


def rotation(quat):
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=float))
    return mat.reshape(3, 3)


def unit(v):
    return v / np.linalg.norm(v)


def camera(side, pose=None):
    if side == "front":
        pos = np.array([0.5, -0.18, 1.25])
        z = unit(pos - [0.15, 0.23, 0.77])
        x = unit(np.cross([0.0, 0.0, 1.0], z))
        return pos, np.stack([x, np.cross(z, x), z]), 48
    sign = 1 if side == "left" else -1
    r = rotation(pose[3:7])
    pos = pose[:3] + r @ [0.0, -sign * 0.1, 0.085]
    z = unit(np.array([0.0, -sign * 0.105, 0.085]))
    x = np.array([sign, 0.0, 0.0])
    return pos, np.stack([x, np.cross(z, x), z]) @ r.T, 70


def pixels(points, cam, shape):
    pos, axes, fov = cam
    local = (points - pos) @ axes.T
    h, w = shape[:2]
    f = h / (2 * np.tan(np.deg2rad(fov / 2)))
    depth = -local[..., 2]
    uv = local[..., :2] * [f, -f] / np.maximum(depth[..., None], 1e-6)
    return (uv + [(w - 1) / 2, (h - 1) / 2]).astype(np.float32)


def plane(image, cam, center, z, half, scale):
    x, y = np.meshgrid(np.arange(-half[0], half[0] + 1), np.arange(-half[1], half[1] + 1))
    pts = np.stack([center[0] + x * scale, center[1] + y * scale, np.full(x.shape, z)], axis=-1)
    uv = pixels(pts, cam, image.shape)
    return cv2.remap(image, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)


def locate_box(image, cam, center, source=False, search=0.065):
    # 在台面坐标下匹配盒沿的两个灰度跃变，四条边共同约束平移和偏航。
    scale = 0.001
    half = np.array([0.1186, 0.1010833] if source else [0.063, 0.035])
    size = np.ceil((half + 0.025) / scale).astype(int)
    margin = int(search / scale)
    patch = plane(image, cam, center, RIM, size + margin, scale)
    g = patch.astype(float)
    neutral = np.clip((g[..., 2] - g[..., 0] + 7) / 14, 0, 1)
    brightness = np.clip((g[..., 0] - 70) / 105, 0, 1)
    signal = (neutral * brightness).astype(np.float32)
    yy, xx = np.mgrid[-size[1] : size[1] + 1, -size[0] : size[0] + 1] * scale
    best = None
    for angle in np.deg2rad(np.arange(-8, 9, 1)):
        c, s = np.cos(angle), np.sin(angle)
        d = np.maximum(abs(c * xx + s * yy) - half[0], abs(-s * xx + c * yy) - half[1])
        ring = (abs(d) < 0.0045).astype(np.float32)
        outside = ((d > 0.008) & (d < 0.014)).astype(np.float32)
        inside = ((d < -0.008) & (d > -0.014)).astype(np.float32)
        kernel = ring / ring.sum() - 0.65 * outside / outside.sum() - 0.35 * inside / inside.sum()
        response = cv2.matchTemplate(signal, kernel, cv2.TM_CCORR)
        _, score, _, loc = cv2.minMaxLoc(response)
        if best is None or score > best[0]:
            best = score, center + (np.array(loc) - margin) * scale, angle
    return best


def refine_rows(image, cam, center):
    # 第一列近端已腾空的区域提供行号，五块顶面的重复亮脊提供亚节距对齐。
    patch = plane(image, cam, center, TOP, (22, 48), 0.001)
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    intensity = np.median(hsv[:, 6:-6, 2].astype(float), axis=1)
    color = np.mean(hsv[:, 6:-6, 1] > 110, axis=1)
    candidates = np.arange(-16.0, 17.0, 0.25)
    centers = 48 + candidates[:, None] + 1000 * PITCH * np.arange(-2, 3)
    axis = np.arange(len(intensity))
    ridge = np.interp(centers, axis, intensity)
    gap = np.interp(centers - 4.4, axis, intensity)
    back = np.interp(centers + 4.4, axis, intensity)
    before = np.interp(centers[:, 0] - 7, axis, color)
    score = (ridge - (gap + back) / 2).mean(axis=1) - 32 * before - 0.25 * abs(candidates)
    return candidates[score.argmax()] / 1000 if score.max() > 6 else 0.0


def colored(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    # 装盒区背景为灰色；金色、抹茶、莓果、可可的色调和明度各异。
    return (hsv[..., 1] > 90) & (hsv[..., 2] > 35)


def table_color(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    patch = hsv[:100]
    table = patch[(patch[..., 1] > 110) & (patch[..., 2] > 45)]
    return np.median(table[:, :2], axis=0) if len(table) else np.array([14.0, 164.0])


def held_offset(image, cam, tcp, table):
    patch = plane(image, cam, tcp[:2], tcp[2] + 0.0172, (36, 23), 0.001)
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV).astype(float)
    hue = abs(hsv[..., 0] - table[0])
    background = (np.minimum(hue, 180 - hue) < 4) & (abs(hsv[..., 1] - table[1]) < 23)
    mask = (hsv[..., 1] > 75) & (hsv[..., 2] > 35) & ~background
    # 斜视下近端竖面也可见。只用顶部远端边缘加已知半宽，避免把竖面算进宽度。
    edges = []
    for row in mask[15:32]:
        x = np.flatnonzero(row[:25])
        if x.size and 2 <= x[0] <= 22 and row[23:48].mean() > 0.65:
            edges.append(x[0])
    occupied = np.flatnonzero(mask[:, 24:48].mean(axis=1) > 0.60)
    if len(edges) < 7 or len(occupied) < 17 or np.ptp(occupied) > 41:
        return None
    offset = np.array([np.median(edges) + 25 - 36, (occupied[0] + occupied[-1]) / 2 - 23])
    return np.clip(offset, -7, 7) / 1000


def occupancy(image, cam, center, yaw):
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    fractions = []
    for direction in (-1, 1):
        patch = plane(image, cam, center + direction * 0.028 * axis, TOP, (13, 9), 0.001)
        fractions.append(colored(patch).mean())
    return np.array(fractions)


def target_rim_shift(image, cam, center, yaw, slot):
    """从空侧看两条长边的外沿，只修正视野可约束的窄轴。"""
    c, s = np.cos(yaw), np.sin(yaw)
    axes = np.array([[c, -s], [s, c]])
    xs = np.linspace(-0.043, 0.043, 24)
    xs = xs[abs(xs - slot * 0.028) > 0.022]
    shifts = np.arange(-8, 8.5, 0.5) * 0.001
    offsets = []
    for side in (-1, 1):
        y = side * 0.041 + shifts[:, None, None] + side * np.array([-0.003, 0.002])[None, :, None]
        x, y = np.broadcast_arrays(xs, y)
        xy = np.stack((x, y), axis=-1) @ axes.T + center
        pts = np.concatenate((xy, np.full((*xy.shape[:-1], 1), RIM)), axis=-1)
        uv = pixels(pts, cam, image.shape)
        maps = uv.reshape(-1, len(xs), 2)
        sample = cv2.remap(image, maps[:, :, 0], maps[:, :, 1], cv2.INTER_LINEAR)
        sample = sample.reshape(*x.shape, 3).astype(float)
        # 外沿跨越银灰盒壁与木色桌面或暗色侧面，排除视野外的采样。
        inner, outer = sample[:, 0], sample[:, 1]
        signal = (inner[:, :, 2] - outer[:, :, 2]) - 0.35 * (inner[:, :, 0] - outer[:, :, 0])
        good = (inner[:, :, 2] > 90) & (inner[:, :, 2] + 5 >= inner[:, :, 0]) & (outer.max(-1) > 0)
        score = np.mean(np.where(good, np.clip(signal, 0, 130), 0), axis=1)
        if score.max() < 16:
            return np.zeros(2)
        plateau = shifts[score >= score.max() * 0.9]
        offsets.append(np.mean(plateau))
    if abs(offsets[0] - offsets[1]) > 0.004:
        return np.zeros(2)
    return axes[:, 1] * np.clip(np.mean(offsets), -0.005, 0.005)
