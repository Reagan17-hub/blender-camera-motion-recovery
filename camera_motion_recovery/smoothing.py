# -*- coding: utf-8 -*-
"""运镜轨迹平滑（SO(3) 测地滤波 + 平移低通滤波 + 焦距平滑）与关键帧稀疏化模块（P1）。

设计要点：
1. 旋转平滑在 SO(3) 切空间（李代数 so(3)）执行局部加权 Karcher 均值，杜绝欧拉角万向锁与 ±180° 跳变；
2. 平滑后立即再次调用 Sim(3) 基准配准（align_solve_to_reference），确保去抖不会引入对齐漂移；
3. 关键帧稀疏化采用 Ramer-Douglas-Peucker（RDP）误差阈值抽稀算法，按位置(mm)、旋转(°)与焦距(mm)
   独立阈值抽稀，与三挡插针密度完全解耦、互不影响。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from .anchor_alignment import align_solve_to_reference, rotation_geodesic_error_deg
from .camera_solve import so3_exp, so3_log
from .deps_and_state import (
    AlignmentReport,
    AnchorConstraint,
    CameraFramePose,
    FocalEstimate,
    ReferenceSnapshot,
    SolveResult,
    Track2D,
    to_f64_contiguous,
)
from .focal_estimation import smooth_focal_curve_regularized


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """构造对称零相位 1D 高斯卷积核。"""
    if sigma <= 1e-4:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(np.ceil(sigma * 2.5)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / float(np.sum(k))


def _pad_linear_extrapolate(arr: np.ndarray, r: int) -> np.ndarray:
    """点对称反演边界延拓（对匀速直线运镜零端点滞后偏差）。"""
    if r <= 0 or len(arr) < 2:
        return arr.copy()
    left = [2.0 * arr[0] - arr[min(len(arr) - 1, k)] for k in range(r, 0, -1)]
    right = [2.0 * arr[-1] - arr[max(0, len(arr) - 1 - k)] for k in range(1, r + 1)]
    return np.vstack([np.array(left, dtype=np.float64), arr, np.array(right, dtype=np.float64)])


def _smooth_so3_sequence(rots: List[np.ndarray], kernel: np.ndarray) -> List[np.ndarray]:
    """在 SO(3) 流形切空间执行零相位局部高斯加权测地平滑（边界点对称外推防端点滞后）。"""
    n = len(rots)
    r = len(kernel) // 2
    if n <= 2 or r == 0:
        return [R.copy() for R in rots]
    # 构造带测地外推边界的旋转序列
    ext: List[np.ndarray] = []
    for k in range(r, 0, -1):
        R_k = rots[min(n - 1, k)]
        d_w = so3_log(rots[0].T @ R_k)
        ext.append(to_f64_contiguous(rots[0] @ so3_exp(-d_w)))
    ext.extend(rots)
    for k in range(1, r + 1):
        R_k = rots[max(0, n - 1 - k)]
        d_w = so3_log(rots[-1].T @ R_k)
        ext.append(to_f64_contiguous(rots[-1] @ so3_exp(-d_w)))

    out: List[np.ndarray] = []
    for i in range(n):
        R_ref = rots[i]
        for _ in range(2):
            omega_avg = np.zeros(3, dtype=np.float64)
            for k_idx, w in enumerate(kernel):
                dR = R_ref.T @ ext[i + k_idx]
                omega_avg += float(w) * so3_log(dR)
            R_ref = to_f64_contiguous(R_ref @ so3_exp(omega_avg))
        out.append(R_ref)
    return out


def smooth_solve_result(
    solve_res: SolveResult,
    pose_strength: float = 0.0,
    focal_strength: float = 0.0,
    reference: Optional[ReferenceSnapshot] = None,
    tracks: Optional[Dict[int, Track2D]] = None,
    anchors: Optional[List[AnchorConstraint]] = None,
    tol_pos_mm: float = 2.0,
    tol_rot_deg: float = 0.2,
    tol_anchor_px: float = 1.0,
    tol_focal_pct: float = 1.0,
    auto_rollback: bool = True,
) -> Tuple[SolveResult, Optional[AlignmentReport]]:
    """对运镜位姿与焦距曲线执行平滑去抖，并在存在基准时自动重新 Sim(3) 配准。"""
    frames = sorted(solve_res.poses.keys())
    n = len(frames)
    new_poses: Dict[int, CameraFramePose] = {f: solve_res.poses[f].copy() for f in frames}

    if n >= 3 and pose_strength > 1e-4:
        sigma = float(np.clip(pose_strength, 0.0, 1.0)) * 3.0
        kernel = _gaussian_kernel_1d(sigma)
        r = len(kernel) // 2

        locs = np.array([new_poses[f].location for f in frames], dtype=np.float64)
        padded = _pad_linear_extrapolate(locs, r)
        sm_locs = np.zeros_like(locs)
        for k_idx, w in enumerate(kernel):
            sm_locs += float(w) * padded[k_idx : k_idx + n]

        rots = [new_poses[f].rotation_mat for f in frames]
        sm_rots = _smooth_so3_sequence(rots, kernel)

        for i, f in enumerate(frames):
            new_poses[f].location = to_f64_contiguous(sm_locs[i])
            new_poses[f].rotation_mat = to_f64_contiguous(sm_rots[i])

    # 独立焦距曲线平滑
    fe = solve_res.focal_estimate
    focal_map = {f: float(new_poses[f].focal_mm) for f in frames}
    if n >= 3 and focal_strength > 1e-4:
        s_f = float(np.clip(focal_strength, 0.0, 1.0))
        raw = np.array([focal_map[f] for f in frames], dtype=np.float64)
        sm_f = smooth_focal_curve_regularized(
            frames, raw, np.ones(n, dtype=np.float64),
            lambda1=0.15 * s_f, lambda2=20.0 * s_f,
        )
        for i, f in enumerate(frames):
            focal_map[f] = float(sm_f[i])
            new_poses[f].focal_mm = float(sm_f[i])

    f_vals = np.array([focal_map[f] for f in frames], dtype=np.float64)
    z_amp = float((f_vals.max() - f_vals.min()) / max(f_vals.min(), 1e-6) * 100.0) if n > 0 else 0.0
    new_fe = FocalEstimate(
        frames=list(frames),
        focal_mm=focal_map,
        sensor_width_mm=fe.sensor_width_mm,
        image_width_px=fe.image_width_px,
        image_height_px=fe.image_height_px,
        principal_point_px=fe.principal_point_px,
        k1=fe.k1,
        k2=fe.k2,
        source=fe.source,
        confidence=fe.confidence,
        has_zoom=z_amp >= 2.5,
        zoom_start_frame=fe.zoom_start_frame,
        zoom_end_frame=fe.zoom_end_frame,
        zoom_amplitude_pct=z_amp,
        dolly_zoom_ambiguous=fe.dolly_zoom_ambiguous,
        warning_msg=fe.warning_msg,
    )

    smoothed = SolveResult(
        density_tier=solve_res.density_tier,
        poses=new_poses,
        points_3d={tid: pt.copy() for tid, pt in solve_res.points_3d.items()},
        focal_estimate=new_fe,
        mean_reproj_error_px=solve_res.mean_reproj_error_px,
        max_reproj_error_px=solve_res.max_reproj_error_px,
        active_track_count=solve_res.active_track_count,
        masked_track_count=solve_res.masked_track_count,
        solver_backend=solve_res.solver_backend,
        degeneracy_warnings=list(solve_res.degeneracy_warnings),
    )

    # 平滑后强制重新做基准 Sim(3) 配准，杜绝平滑引起的整体漂移
    if reference is not None:
        smoothed, report = align_solve_to_reference(
            smoothed,
            reference=reference,
            tracks=tracks or {},
            anchors=anchors,
            tol_pos_mm=tol_pos_mm,
            tol_rot_deg=tol_rot_deg,
            tol_anchor_px=tol_anchor_px,
            tol_focal_pct=tol_focal_pct,
            auto_rollback=auto_rollback,
            refine_with_anchors=False,
        )
        return smoothed, report

    return smoothed, None


# ---------------------------------------------------------------------------
# 关键帧稀疏化（Ramer-Douglas-Peucker，完全独立于插针密度挡位）
# ---------------------------------------------------------------------------

def _interp_pose_error(
    p0: CameraFramePose, p1: CameraFramePose, pm: CameraFramePose, alpha: float
) -> Tuple[float, float, float]:
    """计算中间帧 pm 相对 (p0, p1) 线性/SLERP 插值的位置(mm)、旋转(°)与焦距(mm)误差。"""
    loc_interp = (1.0 - alpha) * p0.location + alpha * p1.location
    pos_mm = float(np.linalg.norm(pm.location - loc_interp) * 1000.0)

    d_omega = so3_log(p0.rotation_mat.T @ p1.rotation_mat)
    rot_interp = p0.rotation_mat @ so3_exp(alpha * d_omega)
    rot_deg = rotation_geodesic_error_deg(pm.rotation_mat, rot_interp)

    f_interp = (1.0 - alpha) * p0.focal_mm + alpha * p1.focal_mm
    focal_mm = abs(float(pm.focal_mm) - f_interp)
    return pos_mm, rot_deg, focal_mm


def sparsify_keyframe_indices(
    poses: Dict[int, CameraFramePose],
    pos_thresh_mm: float = 1.0,
    rot_thresh_deg: float = 0.1,
    focal_thresh_mm: float = 0.15,
) -> List[int]:
    """按误差阈值执行 RDP 递归关键帧抽稀，返回应保留的关键帧帧号列表。"""
    frames = sorted(poses.keys())
    if len(frames) <= 2:
        return frames

    keep_indices = {0, len(frames) - 1}

    def _rdp(i0: int, i1: int) -> None:
        if i1 <= i0 + 1:
            return
        f0, f1 = frames[i0], frames[i1]
        span = max(float(f1 - f0), 1.0)
        p0, p1 = poses[f0], poses[f1]

        worst_idx = -1
        worst_norm_err = 0.0
        for im in range(i0 + 1, i1):
            fm = frames[im]
            alpha = float(fm - f0) / span
            ep, er, ef = _interp_pose_error(p0, p1, poses[fm], alpha)
            norm_e = max(
                ep / max(pos_thresh_mm, 1e-4),
                er / max(rot_thresh_deg, 1e-4),
                ef / max(focal_thresh_mm, 1e-4),
            )
            if norm_e > worst_norm_err:
                worst_norm_err = norm_e
                worst_idx = im

        if worst_norm_err > 1.0 and worst_idx > 0:
            keep_indices.add(worst_idx)
            _rdp(i0, worst_idx)
            _rdp(worst_idx, i1)

    _rdp(0, len(frames) - 1)
    return [frames[i] for i in sorted(keep_indices)]
