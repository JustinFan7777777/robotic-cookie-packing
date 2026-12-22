"""用开局图像中的两片指垫校正腕相机，在腕视可见时重定位两个盒沿。"""

import cv2
import numpy as np
from a3_dual_arm_sim.contracts import EEF_POSE, LEFT_WRIST_IMAGE
from scipy.optimize import least_squares

from .rgb_geometry import camera, locate_box, pixels, rotation


def wrist_camera(pose, calibration):
    pos, axes, fov = camera("left", pose)
    offset = calibration[:3] * 0.003
    correction = cv2.Rodrigues(calibration[3:6] * np.deg2rad(1.0))[0]
    return pos + axes.T @ offset, correction @ axes, fov + 2.0 * calibration[6]


def _pad_landmarks(image, pose):
    # 两垫在全开时相隔 91.36 mm。每片垫的两个上角在开局均突出于夹爪壳体。
    points = []
    measured = []
    h, w = image.shape[:2]
    dark = (image.max(axis=2) < 38).astype(np.uint8)
    for side in (-1, 1):
        local = np.array(
            [
                [side * 0.0456808, 0.002074, 0.010],
                [side * 0.0451808, 0.002074, -0.010],
            ]
        )
        world = pose[:3] + local @ rotation(pose[3:7]).T
        tips = pixels(world, camera("left", pose), image.shape)
        u, v = np.rint(tips[0]).astype(int)
        x0, x1 = max(0, u - 22), min(w, u + 22)
        y0, y1 = max(0, v - 17), min(h, v + 53)
        if x1 <= x0 or y1 <= y0:
            return None
        n, labels, stats, _ = cv2.connectedComponentsWithStats(dark[y0:y1, x0:x1])
        if n < 2:
            return None
        yy, xx = np.where(labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        yy += y0
        xx += x0
        y = yy.min()
        if abs(y - v) > 14:
            return None
        tip = [np.median(xx[yy <= y + 1]), y - 0.5]
        middle = (yy > y + 12) & (yy < y + 31)
        if not middle.any():
            return None
        x = xx[middle].min() if side == 1 else xx[middle].max()
        inner = [x - side * 0.45, np.median(yy[middle & (xx == x)])]
        points.extend(world)
        measured.extend([tip, inner])
    return np.array(points), np.array(measured)


def calibrate_wrist(image, pose):
    correspondences = _pad_landmarks(image, pose)
    zero = np.zeros(7)
    if correspondences is None:
        return zero
    points, measured = correspondences

    def residual(params):
        pos, axes, fov = wrist_camera(pose, params)
        coords = (points - pos) @ axes.T
        focal = image.shape[0] / (2 * np.tan(np.deg2rad(fov / 2)))
        uv = coords[:, :2] / -coords[:, 2:] * [focal, -focal]
        uv += (np.array(image.shape[1::-1]) - 1) / 2
        return np.r_[(uv - measured).ravel(), 0.55 * params]

    fit = least_squares(residual, zero, bounds=(-1.8, 1.8))
    return fit.x if np.max(np.abs(residual(fit.x)[:8])) < 2.5 else zero


def calibrated_boxes(obs, front_source, front_source_yaw, front_box, front_yaw):
    pose = obs[EEF_POSE][:7]
    image = obs[LEFT_WRIST_IMAGE]
    calibration = calibrate_wrist(image, pose)
    cam = wrist_camera(pose, calibration)
    boxes = []
    for src, center, angle, nominal in (
        (True, front_source, front_source_yaw, [0.175, 0.315]),
        (False, front_box, front_yaw, [0.095, 0.100]),
    ):
        score, xy, yaw = locate_box(image, cam, np.array(nominal), source=src, search=0.035)
        if score > (0.20 if src else 0.26):
            # 正面与近端腕视一致时利用两者抑制约一个像素的位姿离散误差。
            xy = (xy + center) / 2 if np.linalg.norm(xy - center) < 0.004 else xy
            boxes.extend([xy, yaw])
        else:
            boxes.extend([center, angle])
    return *boxes, calibration
