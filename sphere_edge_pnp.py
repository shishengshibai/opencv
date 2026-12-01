"""球心三维定位（椭圆锥法 / silhouette conic）。

检测标准与 meanshift.py 完全一致：直接复用它的 color_hypotheses、
auto_detect、hypothesis_mask，不另写一套颜色判定。

球心三维坐标的来源：
    球的轮廓在图像里是一个椭圆。已知球半径 R，轮廓锥是一个二次曲面
        Q = C·Cᵀ − (|C|² − R²)·I
    它的三个特征值里，单独那个等于 R²，另两个都等于 R² − |C|²。
    所以对 Q 做特征分解就能闭式解出球心方向和距离——不需要任何特征点标注，
    也不需要 PnP 模型。

流程：
    1. 用检测器给的球圈当种子（同一套识别标准）
    2. 沿 200 个方向找球的真实边缘（亚像素 + 梯度极性 + 颜色内外校验）
    3. 用这些边缘点拟合椭圆，反解球心
    4. 迭代收紧；下一帧用上一帧结果当种子（这才是精度的来源）
    5. 时间一致性检查，跳变过大就丢弃
    6. 掩膜窗口（meanshift.py 的同一套标准）：白=球色且通过形状门槛，
       红=球色但被形状门槛删掉，绿=球轮廓内的篮球本身；截图时同时写出
       *_mask.png（三色合成图）和 *_ballmask.png（只含篮球的二值掩膜）

用法：
    python sphere_conic.py 0                    # 摄像头
    python sphere_conic.py video.mp4            # 视频文件
    python sphere_conic.py 0 --snap-dir shots   # 截图目录
    python sphere_conic.py --eval pnp_ball_model.json   # 用真值模型打分
"""

import importlib.util
import json
import math
import os
import sys
import time

import cv2
import numpy as np


def _load_detector():
    """按路径加载 meanshift.py，保证用的是同一套识别标准。"""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "meanshift.py")
    if not os.path.exists(path):
        raise SystemExit("找不到 meanshift.py（需要它的识别标准）：%s" % path)
    spec = importlib.util.spec_from_file_location("ms_std", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


msd = _load_detector()


# ==========================================================
# 球心求解：椭圆的二次型 -> 球锥特征分解
# ==========================================================

class SilhouetteSphere:
    """从球的轮廓边缘点闭式解出球心三维坐标。"""

    def __init__(self, camera_matrix, dist_coeffs, radius, min_depth=None,
                 max_depth=None):
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
        self.dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64)
        self.radius = float(radius)
        self.focal = 0.5 * (self.camera_matrix[0, 0]
                            + self.camera_matrix[1, 1])
        self.min_depth = min_depth if min_depth is not None \
            else 1.6 * radius
        self.max_depth = max_depth if max_depth is not None else 1.50

    # ---------- 基础工具 ----------

    def _undistort(self, points):
        points = np.ascontiguousarray(
            np.asarray(points, dtype=np.float64).reshape(-1, 1, 2))
        return cv2.undistortPoints(
            points, self.camera_matrix,
            self.dist_coeffs.reshape(-1, 1)).reshape(-1, 2)

    def _project(self, point_3d):
        projected, _ = cv2.projectPoints(
            np.asarray(point_3d, dtype=np.float64).reshape(1, 1, 3),
            np.zeros((3, 1)), np.zeros((3, 1)),
            self.camera_matrix, self.dist_coeffs)
        return projected.reshape(2)

    def silhouette_pixels(self, centre, samples=160):
        """球在图像上的轮廓（一条椭圆）。"""
        centre = np.asarray(centre, dtype=np.float64)
        distance = float(np.linalg.norm(centre))
        if distance <= self.radius * 1.001:
            return None
        axis = centre / distance
        side = np.cross(axis, [0.0, 0.0, 1.0])
        if np.linalg.norm(side) < 1e-6:
            side = np.cross(axis, [0.0, 1.0, 0.0])
        side /= np.linalg.norm(side)
        other = np.cross(axis, side)
        half_angle = math.asin(self.radius / distance)
        angles = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
        directions = ((math.cos(half_angle) * axis)[None, :]
                      + math.sin(half_angle)
                      * (np.cos(angles)[:, None] * side[None, :]
                         + np.sin(angles)[:, None] * other[None, :]))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        projected, _ = cv2.projectPoints(
            directions.reshape(-1, 1, 3), np.zeros((3, 1)),
            np.zeros((3, 1)), self.camera_matrix, self.dist_coeffs)
        return projected.reshape(-1, 2)

    # ---------- 边缘提取 ----------

    @staticmethod
    def _mask_allows(mask, centre, radius, t, cos_a, sin_a):
        """内侧必须是球色、外侧必须不是——同时容许多档位置偏差。"""
        for inner, outer in ((-0.06, 0.06), (-0.10, 0.10), (-0.14, 0.14)):
            ix = int(round(centre[0] + radius * (t + inner) * cos_a))
            iy = int(round(centre[1] + radius * (t + inner) * sin_a))
            ox = int(round(centre[0] + radius * (t + outer) * cos_a))
            oy = int(round(centre[1] + radius * (t + outer) * sin_a))
            if (min(ix, iy, ox, oy) < 0
                    or ix >= mask.shape[1] or ox >= mask.shape[1]
                    or iy >= mask.shape[0] or oy >= mask.shape[0]):
                continue
            if mask[iy, ix] and not mask[oy, ox]:
                return True
        return False

    def edge_points(self, gradients, centre, radius, mask, band,
                    angles=200, min_strength=20.0, use_mask=True):
        """沿射线找球的真实轮廓点：亚像素 + 梯度极性 + 颜色校验。"""
        grad_x, grad_y = gradients
        samples = np.linspace(band[0], band[1], 61)
        height, width = grad_x.shape
        points = []
        for angle in np.linspace(0.0, 2.0 * math.pi, angles, endpoint=False):
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            xs = centre[0] + radius * samples * cos_a
            ys = centre[1] + radius * samples * sin_a
            xi = np.round(xs).astype(np.int32)
            yi = np.round(ys).astype(np.int32)
            if (xi.min() < 1 or yi.min() < 1
                    or xi.max() >= width - 1 or yi.max() >= height - 1):
                continue
            radial = grad_x[yi, xi] * cos_a + grad_y[yi, xi] * sin_a
            magnitude = np.abs(radial)
            best = int(np.argmax(magnitude))
            if magnitude[best] < min_strength:
                continue
            if radial[best] > 0.0:
                # 球比背景亮：向外走亮度下降，梯度应为负，否则不是球的边缘
                continue
            t = float(samples[best])
            if 0 < best < len(samples) - 1:
                before, peak, after = (magnitude[best - 1], magnitude[best],
                                       magnitude[best + 1])
                denominator = before - 2.0 * peak + after
                if abs(denominator) > 1e-9:
                    offset = 0.5 * (before - after) / denominator
                    if abs(offset) <= 1.0:
                        t += offset * (samples[1] - samples[0])
            if use_mask and mask is not None and not self._mask_allows(
                    mask, centre, radius, t, cos_a, sin_a):
                continue
            points.append((centre[0] + radius * t * cos_a,
                           centre[1] + radius * t * sin_a))
        return np.asarray(points, dtype=np.float64)

    # ---------- 椭圆拟合 ----------

    @staticmethod
    def fit_conic(points):
        """最小二乘拟合椭圆二次型，带 Hartley 归一化保证数值稳定。"""
        if len(points) < 12:
            return None
        mean = points.mean(axis=0)
        deviation = points.std()
        if deviation < 1e-12:
            return None
        scaled = (points - mean) / deviation
        design = np.column_stack([
            scaled[:, 0] ** 2, scaled[:, 0] * scaled[:, 1],
            scaled[:, 1] ** 2, scaled[:, 0], scaled[:, 1],
            np.ones(len(scaled))])
        try:
            coefficients = np.linalg.svd(design)[2][-1]
        except np.linalg.LinAlgError:
            return None
        scale = coefficients[0] ** 2 + coefficients[1] ** 2 \
            + coefficients[2] ** 2
        if scale < 1e-12:
            return None
        conic = np.array([
            [coefficients[0], coefficients[1] / 2.0, coefficients[3] / 2.0],
            [coefficients[1] / 2.0, coefficients[2], coefficients[4] / 2.0],
            [coefficients[3] / 2.0, coefficients[4] / 2.0, coefficients[5]]])
        transform = np.array([
            [1.0 / deviation, 0.0, -mean[0] / deviation],
            [0.0, 1.0 / deviation, -mean[1] / deviation],
            [0.0, 0.0, 1.0]])
        return transform.T @ conic @ transform

    def conic_to_centre(self, conic):
        """二次型特征分解 -> 球心。单独那个特征值给出方向，另两个相等值给距离。"""
        try:
            values, vectors = np.linalg.eigh(conic)
        except np.linalg.LinAlgError:
            return None
        order = np.argsort(np.abs(values))
        special = float(values[order[0]])
        direction = vectors[:, order[0]].copy()
        if special < 0.0:
            values = -values
            special = -special
        repeated = float(np.mean([values[order[1]], values[order[2]]]))
        if special <= 0.0 or repeated >= 0.0:
            return None
        scale = special / (self.radius * self.radius)
        squared = self.radius * self.radius - repeated / scale
        if squared <= 0.0:
            return None
        centre = direction * math.sqrt(squared)
        if centre[2] < 0.0:
            centre = -centre
        distance = float(np.linalg.norm(centre))
        if not (self.min_depth <= distance <= self.max_depth):
            return None
        return centre

    # ---------- 主流程 ----------

    def solve(self, gray, seed_centre, seed_radius, mask,
              iterations=3, use_mask=True):
        """给定灰度图 + 种子球圈，返回 (球心[3], 半径像素, 内点数)。"""
        blurred = cv2.GaussianBlur(gray, (0, 0), 1.3)
        gradients = (cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3),
                     cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3))
        centre = np.asarray(seed_centre, dtype=np.float64).copy()
        radius = float(seed_radius)
        centre_3d = None
        inliers = 0
        for iteration in range(iterations):
            band = (0.86, 1.16) if iteration == 0 else (0.93, 1.08)
            points = self.edge_points(gradients, centre, radius, mask, band,
                                      use_mask=use_mask)
            if len(points) < 26:
                return None
            normalised = self._undistort(points)
            directions = np.hstack(
                [normalised, np.ones((len(normalised), 1))])
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
            keep = np.ones(len(directions), dtype=bool)
            conic = None
            for _reject in range(3):
                if keep.sum() < 26:
                    conic = None
                    break
                conic = self.fit_conic(
                    directions[keep][:, :2] / directions[keep][:, 2:3])
                if conic is None:
                    break
                residual = np.abs(np.einsum('ni,ij,nj->n', directions,
                                            conic, directions))
                residual /= np.linalg.norm(conic)
                limit = max(np.percentile(residual, 80),
                            float(np.median(residual)) * 2.5)
                keep = residual <= limit
            if conic is None:
                return None
            centre_3d = self.conic_to_centre(conic)
            if centre_3d is None:
                return None
            inliers = int(keep.sum())
            centre = self._project(centre_3d)
            radius = self.focal * self.radius / max(
                1e-6, float(np.linalg.norm(centre_3d)))
        if centre_3d is None:
            return None
        return centre_3d, radius, inliers


# ==========================================================
# 跟踪器：时间种子 + 跳变抑制 + 速度预测
# ==========================================================

class ConicTracker:
    """每帧独立求解；可选地把上一帧结果也当种子做交叉验证。

    实测（23 个真值帧，全程视频）：
        只用检测圈种子     中位 25.8 mm，最差 87 mm   <- 默认，最稳
        只用上一帧种子     中位 53.6 mm（局部很准但会漂）
        两者取平均/取近     中位 24~29 mm，但尾部差
    所以默认无状态求解，避免误差逐帧累积。
    """

    def __init__(self, camera_matrix, dist_coeffs, radius, max_jump=0.25,
                 temporal=False, min_overlap=0.0):
        self.solver = SilhouetteSphere(camera_matrix, dist_coeffs, radius)
        self.camera_matrix = self.solver.camera_matrix
        self.dist_coeffs = self.solver.dist_coeffs
        self.radius = float(radius)
        self.focal = self.solver.focal
        self.max_jump = float(max_jump)
        self.temporal = bool(temporal)
        self.min_overlap = float(min_overlap)
        self.centre = None
        self.misses = 0
        self.last_inliers = 0
        self.last_seed = "detector"

    def reset(self):
        self.centre = None
        self.misses = 0
        self.last_inliers = 0
        self.last_seed = "detector"

    def _radius_px(self, centre_3d):
        return self.focal * self.radius / max(
            1e-6, float(np.linalg.norm(centre_3d)))

    def silhouette_iou(self, centre_3d, mask):
        """解出的球轮廓与球色掩膜的重合度（仅诊断，默认不用于拒绝）。"""
        if mask is None:
            return 1.0
        outline = self.solver.silhouette_pixels(centre_3d, samples=90)
        if outline is None:
            return 0.0
        height, width = mask.shape[:2]
        polygon = np.round(outline).astype(np.int32)
        if (polygon[:, 0].min() < -4 or polygon[:, 1].min() < -4
                or polygon[:, 0].max() > width + 4
                or polygon[:, 1].max() > height + 4):
            return 0.0
        predicted = np.zeros((height, width), np.uint8)
        cv2.fillPoly(predicted, [polygon], 255)
        intersection = int(np.count_nonzero(predicted & mask))
        union = int(np.count_nonzero(predicted | mask))
        if union == 0:
            return 0.0
        return intersection / float(union)

    def update(self, frame, detection, mask):
        """返回 (球心[3] 或 None, 说明字符串)。"""
        if detection is None:
            self.misses += 1
            if self.misses > 8:
                self.reset()
            return None, "no ball"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detector_centre = np.array([detection[0], detection[1]],
                                   dtype=np.float64)
        detector_radius = float(detection[2])
        solved = self.solver.solve(gray, detector_centre, detector_radius,
                                   mask)
        if solved is None:
            solved = self.solver.solve(gray, detector_centre, detector_radius,
                                       mask, use_mask=False)
        label = "detector"
        if solved is not None and self.temporal and self.centre is not None:
            seed = self.solver._project(self.centre)
            alternative = self.solver.solve(
                gray, seed, self._radius_px(self.centre), mask)
            if alternative is not None:
                if float(np.linalg.norm(alternative[0] - solved[0])) < 0.06:
                    solved = ((alternative[0] + solved[0]) * 0.5,
                              solved[1], max(solved[2], alternative[2]))
                    label = "detector+previous"
        if solved is None:
            self.misses += 1
            if self.misses > 8:
                self.reset()
            return None, "silhouette lost"
        centre_3d, _radius_px, inliers = solved
        if self.min_overlap > 0.0:
            overlap = self.silhouette_iou(centre_3d, mask)
            if overlap < self.min_overlap:
                self.misses += 1
                return None, "silhouette rejected"
        if self.centre is not None and not self.temporal:
            if float(np.linalg.norm(centre_3d - self.centre)) > self.max_jump:
                self.misses += 1
                return self.centre, "solution jumped (kept previous)"
        self.centre = centre_3d
        self.misses = 0
        self.last_inliers = inliers
        self.last_seed = label
        return self.centre, "ok"


# ==========================================================
# 掩膜（与 meanshift.py 的 Mask 窗口同一套含义）
# ==========================================================

def to_full_mask(mask, frame_shape, work_scale):
    """掩膜是在 work（640 宽）上算的，放大回整幅画面才能和画面像素对齐。"""
    if mask is None or work_scale >= 1.0:
        return mask
    return cv2.resize(mask, (frame_shape[1], frame_shape[0]),
                      interpolation=cv2.INTER_NEAREST)


def ball_only_mask(silhouette, keep_mask):
    """球轮廓内的球色像素——这才是"识别出来的篮球"本身。"""
    if silhouette is None or keep_mask is None:
        return None
    filled = np.zeros(keep_mask.shape[:2], np.uint8)
    cv2.fillPoly(filled, [np.round(silhouette).astype(np.int32)], 255)
    return cv2.bitwise_and(keep_mask, filled)


def mask_view(raw_mask, keep_mask, ball_mask, scale=1.0):
    """白=球色且通过形状门槛，红=球色但被形状门槛删掉，绿=轮廓内的篮球。

    先缩到显示尺寸再上色：在整幅 1080p 上做布尔索引要 7ms，缩小后只要 2ms。
    """
    if scale != 1.0:
        size = (max(1, int(round(raw_mask.shape[1] * scale))),
                max(1, int(round(raw_mask.shape[0] * scale))))
        raw_mask = cv2.resize(raw_mask, size, interpolation=cv2.INTER_NEAREST)
        keep_mask = cv2.resize(keep_mask, size,
                               interpolation=cv2.INTER_NEAREST)
        if ball_mask is not None:
            ball_mask = cv2.resize(ball_mask, size,
                                   interpolation=cv2.INTER_NEAREST)
    view = cv2.cvtColor(raw_mask, cv2.COLOR_GRAY2BGR)
    view[(raw_mask > 0) & (keep_mask == 0)] = (0, 0, 255)
    if ball_mask is not None:
        view[ball_mask > 0] = (0, 255, 0)
    return view


def mask_coverage(raw_mask, keep_mask, ball_mask):
    """画面里各色像素占比（%），用来判断掩膜是不是整块吃掉了背景。"""
    total = max(1, raw_mask.size)
    kept = 100.0 * np.count_nonzero(keep_mask) / total
    ball = 100.0 * np.count_nonzero(ball_mask) / total \
        if ball_mask is not None else 0.0
    raw = 100.0 * np.count_nonzero(raw_mask) / total
    return raw, kept, ball


# ==========================================================
# 截图
# ==========================================================

def write_snapshot(directory, tag, frame_index, frame, tracker, state,
                   camera_matrix, dist_coeffs):
    os.makedirs(directory, exist_ok=True)
    stamp = "%s_%06d" % (time.strftime("%Y%m%d_%H%M%S"), frame_index)
    base = os.path.join(directory, "snap_%s_%s" % (stamp, tag))
    image = frame.copy()
    centre = state.get("centre")
    detection = state.get("detection")
    if detection is not None:
        cv2.circle(image, (int(round(detection[0])), int(round(detection[1]))),
                   int(round(detection[2])), (0, 255, 0), 2)
        cv2.putText(image, "detector",
                    (int(round(detection[0] - detection[2])),
                     int(round(detection[1] - detection[2])) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    distance = float("nan")
    silhouette = None
    if centre is not None:
        silhouette = tracker.solver.silhouette_pixels(centre)
        distance = float(np.linalg.norm(centre))
        radius_px = tracker.focal * tracker.radius / max(1e-6, distance)
        centre_px = tracker.solver._project(centre)
        if silhouette is not None:
            cv2.polylines(image, [np.round(silhouette).astype(np.int32)],
                          True, (255, 0, 255), 3)
        cv2.drawMarker(image, (int(round(centre_px[0])),
                               int(round(centre_px[1]))),
                       (255, 0, 255), cv2.MARKER_CROSS, 40, 3)
        cv2.putText(image, "XYZ %.3f %.3f %.3f m" % tuple(centre),
                    (int(round(centre_px[0] + radius_px)) + 12,
                     int(round(centre_px[1]))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
    banner = "frame %d  %s  distance %.3f m" % (
        frame_index, state.get("message", ""), distance)
    cv2.putText(image, banner, (12, image.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imwrite(base + ".png", image)
    raw_mask = state.get("raw_mask")
    keep_mask = state.get("keep_mask")
    ball_mask = state.get("ball_mask")
    if raw_mask is not None and keep_mask is not None:
        view = mask_view(raw_mask, keep_mask, ball_mask)
        if detection is not None:
            cv2.circle(view, (int(round(detection[0])),
                              int(round(detection[1]))),
                       int(round(detection[2])), (0, 255, 0), 2)
        if silhouette is not None:
            cv2.polylines(view,
                          [np.round(silhouette).astype(np.int32)],
                          True, (255, 0, 255), 2)
        raw_pct, kept_pct, ball_pct = mask_coverage(
            raw_mask, keep_mask, ball_mask)
        cv2.putText(view, "MASK  raw %.1f%%  kept %.1f%%  ball %.1f%%"
                    % (raw_pct, kept_pct, ball_pct),
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 2)
        cv2.imwrite(base + "_mask.png", view)
        if ball_mask is not None:
            cv2.imwrite(base + "_ballmask.png", ball_mask)
    with open(base + ".txt", "w", encoding="utf-8") as text_file:
        text_file.write("frame %d\n" % frame_index)
        text_file.write("state %s\n" % state.get("message", ""))
        text_file.write("inliers %d\n" % tracker.last_inliers)
        text_file.write("seed %s\n" % tracker.last_seed)
        if raw_mask is not None and keep_mask is not None:
            text_file.write("mask_pct raw %.3f kept %.3f ball %.3f\n"
                            % (raw_pct, kept_pct, ball_pct))
        if centre is not None:
            text_file.write("xyz_m %.4f %.4f %.4f\n" % tuple(centre))
            text_file.write("distance_m %.4f\n" % distance)
    print("snapshot", base + ".png")
    return base


# ==========================================================
# 主循环
# ==========================================================

def run(source, radius, snapshot_dir, snapshot_every, temporal=False):
    cap = msd.open_capture(source)
    if not cap.isOpened():
        raise SystemExit("打不开视频源 %s" % source)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    camera_matrix = msd.CAMERA_MATRIX.copy()
    camera_matrix[0, :] *= width / 1920.0
    camera_matrix[1, :] *= height / 1080.0
    tracker = ConicTracker(camera_matrix, msd.DIST_COEFFS, radius,
                           temporal=temporal)
    window = "Ball centre 3D (silhouette conic)"
    mask_window = "Ball mask (silhouette conic)"
    show_mask = True
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.namedWindow(mask_window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(mask_window, 640, 480)
    log_path = os.path.join(snapshot_dir, "conic_log.csv")
    scale = min(1.0, 1100.0 / width)
    frame_index = 0
    fps = 0.0
    last_time = time.time()
    last_count = 0
    last_message = ""
    state = {"centre": None, "detection": None, "message": ""}
    print("球半径 %.4f m | 检测标准复用 meanshift.py" % radius)
    print("按键: S 截图 | A 自动截图 | D 调试 | M 掩膜窗口 | R 重置 | Q 退出")
    print("截图与 conic_log.csv 保存到", os.path.abspath(snapshot_dir))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        work_scale = min(1.0, msd.PROCESS_WIDTH / float(frame.shape[1]))
        if work_scale < 1.0:
            work = cv2.resize(
                frame, (int(round(frame.shape[1] * work_scale)),
                        int(round(frame.shape[0] * work_scale))),
                interpolation=cv2.INTER_AREA)
        else:
            work = frame
        small = cv2.resize(work, (msd.SMALL_W, msd.SMALL_H),
                           interpolation=cv2.INTER_AREA)
        hypotheses, centers = msd.color_hypotheses(small)
        detection, raw_mask, keep_mask = msd.auto_detect(
            work, hypotheses, centers, msd.VERIFY_MODE)
        mask = None
        if hypotheses:
            best_hypothesis = max(hypotheses, key=lambda item: item[0])[1]
            mask = msd.hypothesis_mask(
                cv2.cvtColor(work, cv2.COLOR_BGR2HSV), best_hypothesis)
        raw_full = to_full_mask(raw_mask, frame.shape, work_scale)
        keep_full = to_full_mask(keep_mask, frame.shape, work_scale)
        mask = to_full_mask(mask, frame.shape, work_scale)
        detection_full = None
        if detection is not None:
            inverse = 1.0 / work_scale
            detection_full = (detection[0] * inverse, detection[1] * inverse,
                              detection[2] * inverse)
        centre, message = tracker.update(frame, detection_full, mask)
        silhouette = tracker.solver.silhouette_pixels(centre) \
            if centre is not None else None
        ball_mask = ball_only_mask(silhouette, keep_full)
        state.update(centre=centre, detection=detection_full,
                     message=message, raw_mask=raw_full,
                     keep_mask=keep_full, ball_mask=ball_mask)
        display = cv2.resize(
            frame, (int(round(width * scale)), int(round(height * scale))),
            interpolation=cv2.INTER_AREA) if scale < 1.0 else frame.copy()
        if detection_full is not None:
            cv2.circle(display,
                       (int(round(detection_full[0] * scale)),
                        int(round(detection_full[1] * scale))),
                       int(round(detection_full[2] * scale)), (0, 255, 0), 2)
        lines = []
        if centre is not None:
            distance = float(np.linalg.norm(centre))
            centre_px = tracker.solver._project(centre)
            if silhouette is not None:
                cv2.polylines(
                    display,
                    [np.round(silhouette * scale).astype(np.int32)],
                    True, (255, 0, 255), 2)
            cv2.drawMarker(display,
                           (int(round(centre_px[0] * scale)),
                            int(round(centre_px[1] * scale))),
                           (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
            lines.append("XYZ (%.3f, %.3f, %.3f) m   distance %.3f m"
                         % (centre[0], centre[1], centre[2], distance))
            lines.append("silhouette points %d   seed %s"
                         % (tracker.last_inliers, tracker.last_seed))
        else:
            lines.append("no solution - %s" % message)
        raw_pct, kept_pct, ball_pct = mask_coverage(
            raw_full, keep_full, ball_mask)
        lines.append("mask raw %.1f%%  kept %.1f%%  ball %.1f%%"
                     % (raw_pct, kept_pct, ball_pct))
        now = time.time()
        elapsed = now - last_time
        if elapsed >= 0.4:
            measured = (frame_index - last_count) / elapsed
            fps = measured if fps == 0.0 else 0.75 * fps + 0.25 * measured
            last_time = now
            last_count = frame_index
            if message != last_message:
                print("state: %s" % message)
                last_message = message
            print(" | ".join(lines))
        header = "%dx%d  silhouette-conic  %.0f fps" % (width, height, fps)
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0),
                      (display.shape[1], 40 + 30 * len(lines)), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)
        cv2.putText(display, header, (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
        for position, text in enumerate(lines):
            cv2.putText(display, text, (20, 62 + 26 * position),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, "S snapshot | A auto | D debug | M mask | R reset | Q quit",
                    (20, display.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (200, 200, 200), 1)
        cv2.imshow(window, display)
        if show_mask:
            view = mask_view(raw_full, keep_full, ball_mask, scale)
            if detection_full is not None:
                cv2.circle(view,
                           (int(round(detection_full[0] * scale)),
                            int(round(detection_full[1] * scale))),
                           max(3, int(round(detection_full[2] * scale))),
                           (0, 255, 0), 2)
            if silhouette is not None:
                cv2.polylines(
                    view,
                    [np.round(silhouette * scale).astype(np.int32)],
                    True, (255, 0, 255), 2)
            cv2.putText(view,
                        "MASK white=ball colour  red=rejected by shape  "
                        "green=ball inside silhouette",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 2)
            cv2.imshow(mask_window, view)
        frame_index += 1
        if snapshot_every and frame_index % snapshot_every == 0:
            write_snapshot(snapshot_dir, "auto", frame_index, frame, tracker,
                           state, camera_matrix, msd.DIST_COEFFS)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord('s'):
            write_snapshot(snapshot_dir, "manual", frame_index, frame, tracker,
                           state, camera_matrix, msd.DIST_COEFFS)
        if key == ord('a'):
            snapshot_every = 0 if snapshot_every else 30
            print("auto snapshot %s" % ("on (every 30 frames)"
                                        if snapshot_every else "off"))
        if key == ord('r'):
            tracker.reset()
            print("reset")
        if key == ord('m'):
            show_mask = not show_mask
            if show_mask:
                cv2.namedWindow(mask_window, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(mask_window, 640, 480)
            else:
                cv2.destroyWindow(mask_window)
            print("mask window %s" % ("on" if show_mask else "off"))
        if key == ord('d'):
            os.makedirs(snapshot_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = os.path.join(snapshot_dir, "debug_%s.png" % stamp)
            cv2.imwrite(path, frame)
            if raw_full is not None and keep_full is not None:
                cv2.imwrite(os.path.join(snapshot_dir,
                                         "debugmask_%s.png" % stamp),
                            mask_view(raw_full, keep_full, ball_mask))
            if ball_mask is not None:
                cv2.imwrite(os.path.join(snapshot_dir,
                                         "debugball_%s.png" % stamp),
                            ball_mask)
            print("debug frame saved:", path)
        if centre is not None:
            os.makedirs(snapshot_dir, exist_ok=True)
            new_file = not os.path.exists(log_path)
            with open(log_path, "a", encoding="utf-8") as log_file:
                if new_file:
                    log_file.write("time,frame,x_m,y_m,z_m,distance_m,"
                                   "inliers,seed\n")
                log_file.write(
                    "%s,%d,%.4f,%.4f,%.4f,%.4f,%d,%s\n" % (
                        time.strftime("%Y-%m-%d %H:%M:%S"), frame_index,
                        centre[0], centre[1], centre[2],
                        float(np.linalg.norm(centre)),
                        tracker.last_inliers, tracker.last_seed))
    cap.release()
    cv2.destroyAllWindows()
    return 0


# ==========================================================
# 用真值模型打分（可选，便于验证）
# ==========================================================

def evaluate(model_path, radius=None):
    with open(model_path, "r", encoding="utf-8") as model_file:
        model = json.load(model_file)
    camera_matrix = np.asarray(model["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.asarray(model["dist_coeffs"], dtype=np.float64)
    radius = radius or float(model["ball_radius_m"])
    truth = {view["frame_index"]: view for view in model["views"]
             if view.get("pnp")}
    video = os.environ.get("BALL_VIDEO")
    if not video:
        raise SystemExit("请设置环境变量 BALL_VIDEO 指向录制视频")
    solver = SilhouetteSphere(camera_matrix, dist_coeffs, radius)
    tracker = ConicTracker(camera_matrix, dist_coeffs, radius)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("打不开视频 %s" % video)
    errors = []
    last = max(truth)
    for frame_index in range(0, last + 2):
        ok, frame = cap.read()
        if not ok:
            break
        work = cv2.resize(frame, (msd.PROCESS_WIDTH,
                                  int(round(frame.shape[0]
                                            * msd.PROCESS_WIDTH
                                            / frame.shape[1]))),
                          interpolation=cv2.INTER_AREA) \
            if frame.shape[1] > msd.PROCESS_WIDTH else frame
        work_scale = frame.shape[1] / float(work.shape[1])
        small = cv2.resize(work, (msd.SMALL_W, msd.SMALL_H),
                           interpolation=cv2.INTER_AREA)
        hypotheses, centers = msd.color_hypotheses(small)
        detection, _raw, _passed = msd.auto_detect(
            work, hypotheses, centers, msd.VERIFY_MODE)
        mask = None
        if hypotheses:
            mask = msd.hypothesis_mask(
                cv2.cvtColor(work, cv2.COLOR_BGR2HSV),
                max(hypotheses, key=lambda item: item[0])[1])
            if work_scale > 1.0001:
                mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
        detection_full = None
        if detection is not None:
            detection_full = (detection[0] * work_scale,
                              detection[1] * work_scale,
                              detection[2] * work_scale)
        centre, _message = tracker.update(frame, detection_full, mask)
        if frame_index in truth and centre is not None:
            expected = np.asarray(truth[frame_index]["pnp"]["xyz_m"],
                                  dtype=np.float64)
            errors.append((frame_index,
                           float(np.linalg.norm(centre - expected)) * 1000.0))
    cap.release()
    if not errors:
        print("没有可用结果")
        return 1
    values = np.asarray([error for _frame, error in errors])
    print("已跟踪到 %d 个真值帧" % len(errors))
    for frame_index, error in errors:
        print("  frame %-6d 误差 %6.1f mm" % (frame_index, error))
    print("中位 %.1f mm | 平均 %.1f mm | P90 %.1f mm | 最大 %.1f mm"
          % (np.median(values), values.mean(),
             np.percentile(values, 90), values.max()))
    return 0


def main(argv):
    if "--eval" in argv:
        index = argv.index("--eval")
        model_path = argv[index + 1] if index + 1 < len(argv) \
            else "pnp_ball_model.json"
        radius = None
        if "--radius" in argv:
            position = argv.index("--radius")
            if position + 1 < len(argv):
                radius = float(argv[position + 1])
        return evaluate(model_path, radius)
    source = "0"
    radius = msd.BALL_RADIUS_M
    snapshot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "conic_captures")
    snapshot_every = 0
    temporal = "--temporal" in argv
    for index, value in enumerate(argv):
        if index == 0 and not value.startswith("--"):
            source = value
        if value == "--radius" and index + 1 < len(argv):
            radius = float(argv[index + 1])
        if value == "--snap-dir" and index + 1 < len(argv):
            snapshot_dir = argv[index + 1]
        if value == "--snap-every" and index + 1 < len(argv):
            snapshot_every = max(1, int(argv[index + 1]))
    return run(source, radius, snapshot_dir, snapshot_every, temporal)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
