# -*- coding: utf-8 -*-
"""自动焦距识别、变焦曲线 f(t) 估计与推拉(Dolly)/变焦(Zoom)歧义检测模块。

核心换算公式（严格对应 Blender 相机内参模型）：
1. 像素焦距与毫米焦距换算：
       f_px = (f_mm / sensor_width_mm) * image_width_px
       f_mm = (f_px / image_width_px) * sensor_width_mm
2. 水平视角 FOV（度）：
       FOV_H = 2 * arctan(sensor_width_mm / (2 * f_mm)) * (180 / pi)
3. 35mm 全画幅等效焦距：
       f_35mm = f_mm * (36.0 / sensor_width_mm)

识别优先级策略：
- 第一优先（EXIF_META）：读取视频容器 / EXIF 元数据中的焦距与传感器信息；
- 第二优先（SELF_CALIB）：
  1) 恒定基准焦距：在多对高视差帧上基于基础矩阵 F，构建本质矩阵 E(f) = K(f)^T F K(f)，
     优化最小化奇异值偏差 |sigma_1 - sigma_2| / sigma_1，并用多帧对一致性给出置信度；
  2) 变焦曲线 f(t)：利用去中心化单应矩阵缩放因子与跨深度径向扩张离散度区分「变焦」与「推拉」，
     对逐帧观测焦距 f_obs(t) 施加一阶与二阶时间平滑正则优化：
         min_f  sum_t w_t (f_t - f_obs_t)^2
              + lambda_1 * sum_t (f_{t+1} - f_t)^2
              + lambda_2 * sum_t (f_{t+1} - 2 f_t + f_{t-1})^2
     等价于求解对称正定五对角线性方程组：
         (W + lambda_1 D_1^T D_1 + lambda_2 D_2^T D_2) f = W f_obs
- 第三优先（FALLBACK_35MM）：元数据缺失且几何自标定不可靠（退化场景）时，明确告警并回退至
  35mm 等效焦距，绝不静默输出无依据焦距或产生跳变关键帧。
"""

from __future__ import annotations

import csv
from typing import Dict, List, Optional, Tuple
import numpy as np

from .deps_and_state import FocalEstimate, Track2D, VideoMeta
from .dynamic_mask import (
    estimate_fundamental_8pt,
    estimate_homography_dlt,
    homography_error_px,
    sampson_error_px,
)


def focal_mm_to_px(f_mm: float, sensor_width_mm: float, image_width_px: int) -> float:
    """f_px = (f_mm / sensor_width_mm) * image_width_px。"""
    return float((f_mm / max(sensor_width_mm, 1e-6)) * float(image_width_px))


def focal_px_to_mm(f_px: float, sensor_width_mm: float, image_width_px: int) -> float:
    """f_mm = (f_px / image_width_px) * sensor_width_mm。"""
    return float((f_px / max(float(image_width_px), 1.0)) * sensor_width_mm)


def focal_mm_to_fov_h_deg(f_mm: float, sensor_width_mm: float) -> float:
    """水平视角 FOV_H(°) = 2 * atan(sensor_width / (2 * f_mm)) * 180 / pi。"""
    return float(2.0 * np.degrees(np.arctan2(sensor_width_mm, 2.0 * max(f_mm, 1e-6))))


def smooth_focal_curve_regularized(
    frames: List[int],
    raw_f: np.ndarray,
    weights: np.ndarray,
    lambda1: float = 0.25,
    lambda2: float = 12.0,
    f_min: float = 10.0,
    f_max: float = 300.0,
) -> np.ndarray:
    """带一阶/二阶时间平滑正则项的焦距曲线闭式求解（纯 NumPy，无 SciPy 依赖）。

    目标函数：
        J(f) = (f - f_obs)^T W (f - f_obs) + lambda1 ||D1 f||^2 + lambda2 ||D2 f||^2
    设计说明：
        连续平滑变焦具有非零一阶斜率 f'(t) != 0 但极小二阶加速度 f''(t) ≈ 0，
        因此主平滑项放在二阶差分 lambda2，而一阶项 lambda1 取小值以防止压扁真实变焦斜率。
    正规方程：
        (W + lambda1 D1^T D1 + lambda2 D2^T D2) f = W f_obs
    """
    n = len(frames)
    if n <= 1:
        return np.clip(raw_f.copy(), f_min, f_max)

    W = np.diag(np.maximum(weights.astype(np.float64), 1e-4))
    A = W.copy()

    # 一阶差分矩阵 D1：(n-1, n)
    if n >= 2 and lambda1 > 0.0:
        D1 = np.zeros((n - 1, n), dtype=np.float64)
        idx = np.arange(n - 1)
        D1[idx, idx] = -1.0
        D1[idx, idx + 1] = 1.0
        A += float(lambda1) * (D1.T @ D1)

    # 二阶差分矩阵 D2：(n-2, n)
    if n >= 3 and lambda2 > 0.0:
        D2 = np.zeros((n - 2, n), dtype=np.float64)
        idx = np.arange(n - 2)
        D2[idx, idx] = 1.0
        D2[idx, idx + 1] = -2.0
        D2[idx, idx + 2] = 1.0
        A += float(lambda2) * (D2.T @ D2)

    rhs = W @ raw_f.astype(np.float64)
    try:
        sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        sol = raw_f.astype(np.float64)
    return np.clip(sol, f_min, f_max)


def _matched_points_between(
    tracks: Dict[int, Track2D], f1: int, f2: int
) -> Tuple[np.ndarray, np.ndarray]:
    """提取两帧间所有未被遮罩排除的公共 2D 对应点。"""
    p1: List[List[float]] = []
    p2: List[List[float]] = []
    for tr in tracks.values():
        o1 = tr.observations.get(f1)
        o2 = tr.observations.get(f2)
        if o1 is not None and o2 is not None and not o1.masked_out and not o2.masked_out:
            p1.append([o1.x, o1.y])
            p2.append([o2.x, o2.y])
    if not p1:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    return np.array(p1, dtype=np.float64), np.array(p2, dtype=np.float64)


def _ransac_F_and_H(
    p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator
) -> Tuple[Optional[np.ndarray], float, Optional[np.ndarray], float]:
    """联合估计基础矩阵 F 与单应矩阵 H，返回 (F, F_med_err, H, H_med_err)。"""
    n = len(p1)
    best_F = None
    best_f_cnt = -1
    if n >= 10:
        for _ in range(100):
            idx = rng.choice(n, size=8, replace=False)
            F = estimate_fundamental_8pt(p1[idx], p2[idx])
            if F is None:
                continue
            err = sampson_error_px(p1, p2, F)
            cnt = int(np.sum(err < 1.5))
            if cnt > best_f_cnt:
                best_f_cnt = cnt
                best_F = F
        if best_F is not None:
            inl = sampson_error_px(p1, p2, best_F) < 2.0
            if int(np.sum(inl)) >= 8:
                F2 = estimate_fundamental_8pt(p1[inl], p2[inl])
                if F2 is not None:
                    best_F = F2

    best_H = None
    best_h_cnt = -1
    if n >= 6:
        for _ in range(100):
            idx = rng.choice(n, size=4, replace=False)
            H = estimate_homography_dlt(p1[idx], p2[idx])
            if H is None:
                continue
            err = homography_error_px(p1, p2, H)
            cnt = int(np.sum(err < 2.0))
            if cnt > best_h_cnt:
                best_h_cnt = cnt
                best_H = H
        if best_H is not None:
            inl = homography_error_px(p1, p2, best_H) < 2.5
            if int(np.sum(inl)) >= 4:
                H2 = estimate_homography_dlt(p1[inl], p2[inl])
                if H2 is not None:
                    best_H = H2

    f_err = float(np.median(sampson_error_px(p1, p2, best_F))) if best_F is not None else 999.0
    h_err = float(np.median(homography_error_px(p1, p2, best_H))) if best_H is not None else 999.0
    return best_F, f_err, best_H, h_err


def _focal_from_fundamental_svd(
    F: np.ndarray, cx: float, cy: float, width: int, scale_ratio_2_over_1: float = 1.0
) -> Tuple[Optional[float], float]:
    """利用本质矩阵 E(f1, f2) = K(f2)^T F K(f1) 的双等奇异值性质估计帧 1 像素焦距 f1_px。

    支持变焦场景：当已知帧 2 与帧 1 的视角缩放比 s = f2 / f1 时，令 f2 = s * f1，
    准确内参下 E = K(s*f)^T F K(f) 严格满足 sigma_1 == sigma_2 > 0。
    在合理焦距区间 [0.45*W, 2.8*W] 内搜索极小化 (sigma_1 - sigma_2)/(sigma_1 + eps)，
    同时输出代价谷底尖锐度作为几何可辨识置信度。
    """
    s_r = float(np.clip(scale_ratio_2_over_1, 0.5, 2.0))
    f_grid = np.geomspace(0.45 * width, 2.8 * width, 120)
    costs = np.empty_like(f_grid)
    for i, f in enumerate(f_grid):
        K1 = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        K2 = np.array([[f * s_r, 0.0, cx], [0.0, f * s_r, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        E = K2.T @ F @ K1
        s = np.linalg.svd(E, compute_uv=False)
        costs[i] = (s[0] - s[1]) / max(float(s[0]), 1e-12)

    best_i = int(np.argmin(costs))
    lo = f_grid[max(0, best_i - 2)]
    hi = f_grid[min(len(f_grid) - 1, best_i + 2)]
    fine = np.linspace(lo, hi, 40)
    fine_costs = np.empty_like(fine)
    for i, f in enumerate(fine):
        K1 = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        K2 = np.array([[f * s_r, 0.0, cx], [0.0, f * s_r, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        s = np.linalg.svd(K2.T @ F @ K1, compute_uv=False)
        fine_costs[i] = (s[0] - s[1]) / max(float(s[0]), 1e-12)
    fi = int(np.argmin(fine_costs))
    f_est = float(fine[fi])
    min_c = float(fine_costs[fi])

    med_c = float(np.median(costs))
    sharpness = max(0.0, (med_c - min_c) / max(med_c, 1e-4))
    at_edge = (best_i <= 1) or (best_i >= len(f_grid) - 2)
    if at_edge or min_c > 0.25:
        return f_est, float(0.15 * sharpness)
    conf = float(np.clip(sharpness * (1.0 - min_c * 2.0), 0.0, 1.0))
    return f_est, conf


def _extract_centered_zoom_scale(
    p1: np.ndarray, p2: np.ndarray, H: Optional[np.ndarray], cx: float, cy: float
) -> Tuple[float, float]:
    """估计两帧间的各向同性视角缩放比 s = f2 / f1 及其跨深度一致性离散度。

    原理：
    - 纯变焦时，去中心化单应局部雅可比行列式 sqrt(|det(J)|) = f2 / f1，且所有点（无论远近）
      的径向扩张比一致；
    - 推拉镜头（Dolly）时，近景目标扩张快、远景目标扩张慢，导致径向缩放离散度显著增大。
    返回 (scale_ratio, radial_dispersion)。
    """
    if H is not None:
        # 计算中心点 (cx, cy) 处单应映射的 2x2 雅可比矩阵
        c_h = np.array([cx, cy, 1.0], dtype=np.float64)
        q = H @ c_h
        if abs(q[2]) > 1e-6:
            qx, qy = q[0] / q[2], q[1] / q[2]
            J = np.array([
                [(H[0, 0] - qx * H[2, 0]) / q[2], (H[0, 1] - qx * H[2, 1]) / q[2]],
                [(H[1, 0] - qy * H[2, 0]) / q[2], (H[1, 1] - qy * H[2, 1]) / q[2]],
            ], dtype=np.float64)
            det_j = abs(float(np.linalg.det(J)))
            if 0.25 < det_j < 4.0:
                scale_h = float(np.sqrt(det_j))
            else:
                scale_h = 1.0
        else:
            scale_h = 1.0
    else:
        scale_h = 1.0

    # 结合跨深度点对的去平移后径向缩放离散度（检测推拉 vs 变焦）
    center = np.array([cx, cy], dtype=np.float64)
    # 先用中位平移粗略抵消相机小角旋转带来的全局平移
    shift = np.median(p2 - p1, axis=0)
    r1 = np.linalg.norm(p1 - center, axis=1)
    r2 = np.linalg.norm((p2 - shift) - center, axis=1)
    far_center = r1 > max(cx, cy) * 0.15
    if int(np.sum(far_center)) >= 8:
        ratios = r2[far_center] / np.maximum(r1[far_center], 1e-6)
        med_r = float(np.median(ratios))
        mad_r = float(np.median(np.abs(ratios - med_r))) * 1.4826
    else:
        mad_r = 0.2

    return float(np.clip(scale_h, 0.5, 2.0)), float(mad_r)


def _check_exposure_jump(frames_gray: Dict[int, np.ndarray], frames: List[int]) -> bool:
    """检测是否存在剧烈曝光跳变（可能破坏光流与焦距稳定估计）。"""
    if len(frames) < 3:
        return False
    means = np.array([float(frames_gray[f].mean()) for f in frames], dtype=np.float64)
    diffs = np.abs(np.diff(means))
    return bool(float(diffs.max()) > 35.0)


def estimate_focal_and_zoom(
    meta: VideoMeta,
    tracks: Dict[int, Track2D],
    frames_gray: Dict[int, np.ndarray],
    sensor_width_mm: float = 36.0,
    allow_auto_focal: bool = True,
    allow_zoom: bool = True,
    manual_focal_mm: float = 35.0,
    principal_point_px: Optional[Tuple[float, float]] = None,
    k1: float = 0.0,
    k2: float = 0.0,
    locked_reference: Optional[FocalEstimate] = None,
    lock_to_reference: bool = True,
    smooth_lambda1: float = 0.25,
    smooth_lambda2: float = 12.0,
) -> FocalEstimate:
    """按优先级自动识别视频焦距与逐帧变焦曲线 f(t)。"""
    frames = sorted(frames_gray.keys())
    if not frames:
        raise ValueError("无有效视频帧，无法识别焦距。")

    w, h = meta.width, meta.height
    cx, cy = principal_point_px if principal_point_px is not None else (w * 0.5, h * 0.5)
    sw = max(float(sensor_width_mm), 1.0)
    fallback_f_mm = float(35.0 * sw / 36.0)

    # 情形 0：重算/切换插针密度时默认锁定对齐基准焦距曲线
    if lock_to_reference and locked_reference is not None:
        ref_map = {}
        ref_frames = sorted(locked_reference.focal_mm.keys())
        ref_vals = np.array([locked_reference.focal_mm[f] for f in ref_frames], dtype=np.float64)
        for f in frames:
            if f in locked_reference.focal_mm:
                ref_map[f] = float(locked_reference.focal_mm[f])
            else:
                ref_map[f] = float(np.interp(float(f), ref_frames, ref_vals))
        return FocalEstimate(
            frames=frames,
            focal_mm=ref_map,
            sensor_width_mm=locked_reference.sensor_width_mm,
            image_width_px=w,
            image_height_px=h,
            principal_point_px=locked_reference.principal_point_px,
            k1=locked_reference.k1,
            k2=locked_reference.k2,
            source="LOCKED_REF",
            confidence=locked_reference.confidence,
            has_zoom=locked_reference.has_zoom,
            zoom_start_frame=locked_reference.zoom_start_frame,
            zoom_end_frame=locked_reference.zoom_end_frame,
            zoom_amplitude_pct=locked_reference.zoom_amplitude_pct,
            dolly_zoom_ambiguous=locked_reference.dolly_zoom_ambiguous,
            warning_msg="已按对齐保护策略锁定基准焦距曲线（可在焦距面板解除锁定重算）。",
        )

    # 情形 1：用户关闭自动识别，手动指定单一焦距
    if not allow_auto_focal:
        f_man = float(np.clip(manual_focal_mm, 8.0, 400.0))
        return FocalEstimate(
            frames=frames,
            focal_mm={f: f_man for f in frames},
            sensor_width_mm=sw,
            image_width_px=w,
            image_height_px=h,
            principal_point_px=(cx, cy),
            k1=k1,
            k2=k2,
            source="MANUAL",
            confidence=1.0,
            has_zoom=False,
            warning_msg="",
        )

    warnings: List[str] = []
    if _check_exposure_jump(frames_gray, frames):
        warnings.append("检测到剧烈曝光变化，已加强焦距平滑抑制跳变。")

    # ------------------------------------------------------------------
    # 第一优先：读取视频容器 / EXIF 元数据焦距
    # ------------------------------------------------------------------
    meta_f_mm: Optional[float] = None
    if meta.exif_focal_35mm is not None:
        meta_f_mm = float(meta.exif_focal_35mm * sw / 36.0)
    elif meta.exif_focal_mm is not None:
        if meta.exif_sensor_width_mm and meta.exif_sensor_width_mm > 1.0:
            meta_f_mm = float(meta.exif_focal_mm * (sw / meta.exif_sensor_width_mm))
        else:
            meta_f_mm = float(meta.exif_focal_mm)

    # ------------------------------------------------------------------
    # 第二优先：先估计逐帧相对变焦缩放曲线 s(t)=f(t)/f(0)，再结合 s(t) 做变焦兼容
    # 的多视本质矩阵自标定，彻底消除变焦段对基准焦距估计的干扰。
    # ------------------------------------------------------------------
    rng = np.random.default_rng(5301)
    n_fr = len(frames)
    low_texture = len([t for t in tracks.values() if t.active_length() >= 2]) < 15

    # 步骤 2A：先统计逐帧单应缩放比 s(t) 与跨深度径向离散度（用于推拉/变焦判别）
    cum_scale = np.ones((n_fr,), dtype=np.float64)
    obs_w = np.ones((n_fr,), dtype=np.float64) * 1.0
    dispersions: List[float] = []
    valid_steps = 0

    if allow_zoom and n_fr >= 3 and not low_texture:
        for i in range(1, n_fr):
            f_prev = frames[i - 1]
            f_curr = frames[i]
            p1, p2 = _matched_points_between(tracks, f_prev, f_curr)
            if len(p1) < 8:
                cum_scale[i] = cum_scale[i - 1]
                obs_w[i] = 0.15
                continue
            _, _, H, h_err = _ransac_F_and_H(p1, p2, rng)
            step_s, rad_disp = _extract_centered_zoom_scale(p1, p2, H, cx, cy)
            step_s = float(np.clip(step_s, 0.90, 1.10))
            cum_scale[i] = cum_scale[i - 1] * step_s
            dispersions.append(rad_disp)
            obs_w[i] = float(np.clip(len(p1) / 35.0, 0.35, 2.0)) / max(1.0, h_err * 0.4)
            valid_steps += 1

    # 步骤 2B：在多对宽基线帧上用变焦补偿后的 E = K(f0*sj)^T F K(f0*si) 估计基准焦距 f0
    pair_f_ests: List[float] = []
    pair_confs: List[float] = []
    planar_votes = 0
    total_pairs = 0
    stride = max(1, n_fr // 5)
    for i in range(0, n_fr - stride, max(1, stride // 2)):
        j = min(n_fr - 1, i + stride)
        f1, f2 = frames[i], frames[j]
        p1, p2 = _matched_points_between(tracks, f1, f2)
        if len(p1) < 12:
            continue
        disp = float(np.median(np.linalg.norm(p2 - p1, axis=1)))
        if disp < 2.0:
            continue
        total_pairs += 1
        F, f_err, H, h_err = _ransac_F_and_H(p1, p2, rng)
        if h_err < max(1.3, f_err * 1.15):
            planar_votes += 1
        if F is not None and f_err < 3.0:
            ratio_ji = float(cum_scale[j] / max(cum_scale[i], 1e-6)) if allow_zoom else 1.0
            f1_px, conf = _focal_from_fundamental_svd(F, cx, cy, w, scale_ratio_2_over_1=ratio_ji)
            if f1_px is not None and conf > 0.08:
                f0_px = f1_px / max(float(cum_scale[i]), 1e-6)
                pair_f_ests.append(focal_px_to_mm(f0_px, sw, w))
                pair_confs.append(conf)

    is_degenerate_plane_or_rot = (total_pairs > 0 and (planar_votes / total_pairs) >= 0.85)
    if low_texture:
        warnings.append("画面有效静态纹理特征偏少，焦距自标定置信度受限。")
    if is_degenerate_plane_or_rot:
        warnings.append("检测到纯旋转或大面积主平面退化特征，单应结构占主导，几何焦距辨识度降低。")

    # 融合首帧基准焦距 f0 与置信度
    if meta_f_mm is not None:
        base_f_mm = float(np.clip(meta_f_mm, 10.0, 300.0))
        source = "EXIF_META"
        confidence = 0.92
    elif pair_f_ests:
        weights_p = np.array(pair_confs, dtype=np.float64)
        base_f_mm = float(np.sum(np.array(pair_f_ests) * weights_p) / np.sum(weights_p))
        spread = float(np.std(pair_f_ests) / max(base_f_mm, 1e-6)) if len(pair_f_ests) > 1 else 0.12
        mean_c = float(np.mean(weights_p))
        confidence = float(np.clip(mean_c * max(0.30, 1.0 - spread * 1.8), 0.15, 0.90))
        if is_degenerate_plane_or_rot:
            confidence *= 0.55
        if low_texture:
            confidence *= 0.65
        if confidence < 0.28:
            source = "FALLBACK_35MM"
            base_f_mm = fallback_f_mm
            warnings.append(
                f"自标定置信度过低（{confidence:.2f}），已安全回退至 35mm 等效默认焦距（{base_f_mm:.1f} mm）。"
            )
        else:
            source = "SELF_CALIB"
    else:
        source = "FALLBACK_35MM"
        base_f_mm = fallback_f_mm
        confidence = 0.20
        warnings.append(
            f"未检测到视频 EXIF 焦距且轨迹视差不足以完成可靠自标定，已回退至 35mm 等效焦距（{base_f_mm:.1f} mm）。"
        )

    # 步骤 2C：推拉/变焦歧义检测与一阶/二阶正则平滑焦距曲线 f(t)
    raw_f = np.full((n_fr,), base_f_mm, dtype=np.float64)
    dolly_ambiguous = False
    has_zoom = False
    zoom_start = frames[0]
    zoom_end = frames[0]
    zoom_amp_pct = 0.0

    if allow_zoom and valid_steps >= 2 and not low_texture:
        med_disp = float(np.median(dispersions)) if dispersions else 0.0
        scale_span = float(cum_scale.max() / max(cum_scale.min(), 1e-6) - 1.0)

        if scale_span > 0.04:
            if med_disp > 0.095 and is_degenerate_plane_or_rot:
                dolly_ambiguous = True
                warnings.append(
                    "存在「推拉(Dolly)与变焦(Zoom)」视觉歧义：画面缩放伴随深度/平面退化，"
                    "请在面板核验并在「锁定焦距 / 允许变焦」间切换。"
                )
                cum_scale = 1.0 + (cum_scale - 1.0) * 0.5
                confidence = min(confidence, 0.55)
            elif med_disp > 0.14 and not is_degenerate_plane_or_rot:
                dolly_ambiguous = True
                warnings.append(
                    "检测到强视差径向扩张（疑似推拉运镜而非纯变焦），已抑制误变焦并交由联合 BA 解耦。"
                )
                cum_scale = np.ones((n_fr,), dtype=np.float64)

        raw_f = base_f_mm * cum_scale
        exp_jump = _check_exposure_jump(frames_gray, frames)
        l1 = smooth_lambda1 * (3.0 if exp_jump else 1.0)
        l2 = smooth_lambda2 * (3.0 if exp_jump else 1.0)
        smooth_f = smooth_focal_curve_regularized(frames, raw_f, obs_w, l1, l2)
    else:
        smooth_f = raw_f

    f_min_v = float(smooth_f.min())
    f_max_v = float(smooth_f.max())
    zoom_amp_pct = float((f_max_v - f_min_v) / max(f_min_v, 1e-6) * 100.0)
    if zoom_amp_pct >= 2.5 and allow_zoom:
        has_zoom = True
        grad = np.abs(np.gradient(smooth_f))
        active_z = np.where(grad > max(0.05, float(grad.max()) * 0.2))[0]
        if len(active_z) > 0:
            zoom_start = frames[int(active_z[0])]
            zoom_end = frames[int(active_z[-1])]
    else:
        # 微小抖动小于 2.5% 时锁定为平稳常焦，避免无意义焦距抖动
        if not allow_zoom or zoom_amp_pct < 2.0:
            mean_f = float(np.mean(smooth_f))
            smooth_f = np.full((n_fr,), mean_f, dtype=np.float64)
            zoom_amp_pct = 0.0
            has_zoom = False

    focal_map = {frames[i]: float(smooth_f[i]) for i in range(n_fr)}
    return FocalEstimate(
        frames=frames,
        focal_mm=focal_map,
        sensor_width_mm=sw,
        image_width_px=w,
        image_height_px=h,
        principal_point_px=(cx, cy),
        k1=float(k1),
        k2=float(k2),
        source=source,
        confidence=float(np.clip(confidence, 0.0, 1.0)),
        has_zoom=has_zoom,
        zoom_start_frame=zoom_start,
        zoom_end_frame=zoom_end,
        zoom_amplitude_pct=zoom_amp_pct,
        dolly_zoom_ambiguous=dolly_ambiguous,
        warning_msg=" ".join(warnings),
    )


def export_focal_curve_csv(focal_est: FocalEstimate, filepath: str) -> int:
    """导出逐帧焦距曲线 CSV（帧号、焦距mm、35mm等效、水平视角FOV°）。"""
    rows = 0
    with open(filepath, "w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["frame", "focal_mm", "focal_35mm_eq", "fov_h_deg", "focal_px"])
        for f in sorted(focal_est.focal_mm.keys()):
            writer.writerow([
                f,
                f"{focal_est.focal_mm[f]:.4f}",
                f"{focal_est.focal_35mm_eq(f):.4f}",
                f"{focal_est.fov_h_deg(f):.4f}",
                f"{focal_est.focal_px(f):.2f}",
            ])
            rows += 1
    return rows


def import_focal_curve_csv(
    filepath: str,
    target_frames: List[int],
    sensor_width_mm: float,
    width: int,
    height: int,
) -> FocalEstimate:
    """从 CSV 导入手动编辑或外部测量的逐帧焦距曲线。"""
    loaded_f: List[int] = []
    loaded_v: List[float] = []
    with open(filepath, "r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            if "frame" in row and "focal_mm" in row:
                loaded_f.append(int(float(row["frame"])))
                loaded_v.append(float(row["focal_mm"]))
    if not loaded_f:
        raise ValueError("CSV 中未解析到有效的 frame / focal_mm 列。")

    order = np.argsort(loaded_f)
    lf = np.array(loaded_f, dtype=np.float64)[order]
    lv = np.array(loaded_v, dtype=np.float64)[order]
    focal_map = {
        f: float(np.clip(np.interp(float(f), lf, lv), 8.0, 400.0))
        for f in target_frames
    }
    vals = np.array(list(focal_map.values()), dtype=np.float64)
    amp = float((vals.max() - vals.min()) / max(vals.min(), 1e-6) * 100.0)
    return FocalEstimate(
        frames=list(target_frames),
        focal_mm=focal_map,
        sensor_width_mm=sensor_width_mm,
        image_width_px=width,
        image_height_px=height,
        principal_point_px=(width * 0.5, height * 0.5),
        source="MANUAL",
        confidence=1.0,
        has_zoom=amp >= 2.0,
        zoom_start_frame=target_frames[0],
        zoom_end_frame=target_frames[-1],
        zoom_amplitude_pct=amp,
        warning_msg="已从 CSV 导入自定义焦距曲线。",
    )
