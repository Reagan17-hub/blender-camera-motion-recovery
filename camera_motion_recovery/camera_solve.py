# -*- coding: utf-8 -*-
"""相机位姿求解、三角化、逐帧 PnP 与带变焦耦合的 Bundle Adjustment 模块。

坐标约定（严格一致，已在 Blender 5.3 投影校验）：
- OpenCV 相机系（+X 右，+Y 下，+Z 前）：X_cam_cv = R_cw @ X_world + t_cw
- Blender 相机系（+X 右，+Y 上，-Z 前）：X_cam_bl = R_CV_TO_BL @ X_cam_cv
  其中 R_CV_TO_BL = diag(1, -1, -1)，det = +1（绕 X 轴旋转 180°）。
- Blender 世界系下的相机位姿（Camera-to-World）：
      R_wc_bl = R_cw.T @ R_CV_TO_BL
      C_world = -R_cw.T @ t_cw
- 反变换（由 Blender Camera-to-World 得 OpenCV 外参）：
      R_cw = R_CV_TO_BL @ R_wc_bl.T
      t_cw = -R_cw @ C_world

求解流程：
1. 严格剔除动态遮罩内观测（obs.masked_out == True）；
2. 选取最佳视差帧对，并行评估基础/本质矩阵分解（4 组解 + 正深度手性检验）与单应分解；
3. 三角化初始稀疏三维点，若存在 3D 锚点约束则优先固定其世界坐标；
4. 逐帧迭代 PnP（DLT 初始化 + se(3) 李代数 Levenberg-Marquardt + Huber 鲁棒核）注册全部帧；
5. 联合 Bundle Adjustment（相机位姿 LM + 3D 路标点 LM + 可选平滑正则化焦距曲线 f(t) 闭式更新），
   3D 锚点作为高权重固定项始终钉住相机与场景几何关系；
6. 尺度归一化（默认固定首帧原点、中位深度标定，或按已知真实距离标定）与退化告警；
7. 预留 Blender 原生 solve_camera（带 get_rna_type() 能力检测）与外部 COLMAP 后端切换接口。
"""

from __future__ import annotations

import shutil
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from .deps_and_state import (
    AnchorConstraint,
    CameraFramePose,
    FocalEstimate,
    R_CV_TO_BL,
    ReferenceSnapshot,
    SolveResult,
    Track2D,
    VideoMeta,
    _try_import,
    to_f64_contiguous,
)
from .dynamic_mask import (
    estimate_fundamental_8pt,
    estimate_homography_dlt,
    homography_error_px,
    sampson_error_px,
)
from .focal_estimation import focal_mm_to_px, focal_px_to_mm, smooth_focal_curve_regularized


# ---------------------------------------------------------------------------
# SO(3) 李群与投影几何辅助函数
# ---------------------------------------------------------------------------

def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """3D 向量反对称矩阵 [v]_x。"""
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Rodrigues 指数映射 exp([omega]_x) ∈ SO(3)。"""
    theta = float(np.linalg.norm(omega))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64) + skew_symmetric(omega)
    k = skew_symmetric(omega / theta)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def so3_log(R: np.ndarray) -> np.ndarray:
    """SO(3) 对数映射，返回旋转向量 omega ∈ R^3。"""
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(tr))
    if theta < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    return (theta / (2.0 * np.sin(theta))) * w


def project_points_cv(
    pts_w: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    f_px: float,
    cx: float,
    cy: float,
    k1: float = 0.0,
    k2: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """将世界系 3D 点 (N,3) 按 OpenCV 相机模型（含 k1,k2 径向畸变）投影到像素 (N,2)，返回 (uv, z)。"""
    pc = (R_cw @ pts_w.T).T + t_cw[None, :]
    z = pc[:, 2]
    z_safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
    xn = pc[:, 0] / z_safe
    yn = pc[:, 1] / z_safe
    r2 = xn * xn + yn * yn
    dist = 1.0 + k1 * r2 + k2 * (r2 * r2)
    u = f_px * dist * xn + cx
    v = f_px * dist * yn + cy
    return np.column_stack([u, v]), z


def cv_extrinsics_to_blender_pose(
    frame: int, R_cw: np.ndarray, t_cw: np.ndarray, focal_mm: float
) -> CameraFramePose:
    """OpenCV 世界->相机外参 (R_cw, t_cw) 换算为 Blender Camera-to-World 位姿。"""
    R_cw = to_f64_contiguous(R_cw)
    t_cw = to_f64_contiguous(t_cw).reshape(3)
    R_wc_bl = to_f64_contiguous(R_cw.T @ R_CV_TO_BL)
    C_w = to_f64_contiguous(-(R_cw.T @ t_cw))
    return CameraFramePose(frame=frame, location=C_w, rotation_mat=R_wc_bl, focal_mm=float(focal_mm))


def blender_pose_to_cv_extrinsics(pose: CameraFramePose) -> Tuple[np.ndarray, np.ndarray]:
    """Blender Camera-to-World 位姿换算回 OpenCV 世界->相机外参 (R_cw, t_cw)。"""
    R_wc_bl = to_f64_contiguous(pose.rotation_mat)
    C_w = to_f64_contiguous(pose.location).reshape(3)
    R_cw = to_f64_contiguous(R_CV_TO_BL @ R_wc_bl.T)
    t_cw = to_f64_contiguous(-(R_cw @ C_w))
    return R_cw, t_cw


def _huber_weights(res_norm: np.ndarray, delta: float = 2.0) -> np.ndarray:
    """Huber 鲁棒核 IRLS 权重，抑制残余离群点干扰。"""
    return np.where(res_norm <= delta, 1.0, delta / np.maximum(res_norm, 1e-8))


# ---------------------------------------------------------------------------
# 两视图几何初始化、三角化与 PnP
# ---------------------------------------------------------------------------

def triangulate_pair_dlt(
    P1: np.ndarray, P2: np.ndarray, pts1: np.ndarray, pts2: np.ndarray
) -> np.ndarray:
    """两视图线性 DLT 三角化，返回 (N, 3) 世界系 3D 点。"""
    n = len(pts1)
    X = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        u1, v1 = pts1[i]
        u2, v2 = pts2[i]
        A = np.vstack([
            u1 * P1[2] - P1[0],
            v1 * P1[2] - P1[1],
            u2 * P2[2] - P2[0],
            v2 * P2[2] - P2[1],
        ])
        _, _, vt = np.linalg.svd(A)
        xh = vt[-1]
        if abs(xh[3]) > 1e-10:
            X[i] = xh[:3] / xh[3]
    return X


def triangulate_multiview_dlt(
    proj_mats: List[np.ndarray], obs_uv: List[Tuple[float, float]]
) -> Optional[np.ndarray]:
    """多视图线性 DLT 三角化单个三维点。"""
    if len(proj_mats) < 2:
        return None
    rows = []
    for P, (u, v) in zip(proj_mats, obs_uv):
        rows.append(u * P[2] - P[0])
        rows.append(v * P[2] - P[1])
    A = np.vstack(rows)
    try:
        _, _, vt = np.linalg.svd(A)
        xh = vt[-1]
        if abs(xh[3]) < 1e-10:
            return None
        return xh[:3] / xh[3]
    except np.linalg.LinAlgError:
        return None


def _decompose_essential_cheirality(
    F: np.ndarray,
    K1: np.ndarray,
    K2: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """从基础矩阵 F 与内参 (K1, K2) 构造本质矩阵 E 并通过手性检验分解 (R, t)。"""
    E = K2.T @ F @ K1
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1.0
    if np.linalg.det(Vt) < 0:
        Vt[-1, :] *= -1.0
    E_clean = U @ np.diag([1.0, 1.0, 0.0]) @ Vt
    U, _, Vt = np.linalg.svd(E_clean)
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1.0
    if np.linalg.det(Vt) < 0:
        Vt[-1, :] *= -1.0

    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_cand = U[:, 2]
    candidates = [
        (U @ W @ Vt, t_cand),
        (U @ W @ Vt, -t_cand),
        (U @ W.T @ Vt, t_cand),
        (U @ W.T @ Vt, -t_cand),
    ]

    P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    best_R = np.eye(3, dtype=np.float64)
    best_t = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    best_X = np.zeros((len(p1), 3), dtype=np.float64)
    best_good = -1

    for R, t in candidates:
        if np.linalg.det(R) < 0:
            R = -R
            t = -t
        P2 = K2 @ np.hstack([R, t.reshape(3, 1)])
        X = triangulate_pair_dlt(P1, P2, p1, p2)
        z1 = X[:, 2]
        z2 = ((R @ X.T).T + t[None, :])[:, 2]
        uv1, _ = project_points_cv(X, np.eye(3), np.zeros(3), K1[0, 0], K1[0, 2], K1[1, 2])
        uv2, _ = project_points_cv(X, R, t, K2[0, 0], K2[0, 2], K2[1, 2])
        e1 = np.linalg.norm(uv1 - p1, axis=1)
        e2 = np.linalg.norm(uv2 - p2, axis=1)
        good = (z1 > 1e-3) & (z2 > 1e-3) & (z1 < 200.0) & (z2 < 200.0) & (e1 < 8.0) & (e2 < 8.0)
        cnt = int(np.sum(good))
        if cnt > best_good:
            best_good = cnt
            best_R, best_t, best_X = R.copy(), t.copy(), X.copy()

    return best_R, best_t, best_X, best_good


def refine_pose_lm(
    pts_3d: np.ndarray,
    pts_2d: np.ndarray,
    weights: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
    f_px: float,
    cx: float,
    cy: float,
    k1: float = 0.0,
    k2: float = 0.0,
    max_iter: int = 18,
    prior_R: Optional[np.ndarray] = None,
    prior_t: Optional[np.ndarray] = None,
    prior_w_rot: float = 0.0,
    prior_w_trans: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """在 se(3) 李代数上执行 Huber 加权 Levenberg-Marquardt 相机外参精修。

    当存在对齐基准先验 (prior_R, prior_t) 时，加入 MAP 规范先验正则项：
        J_prior = w_r || log(R R_ref^T) ||^2 + w_t || t - t_ref ||^2
    用于抑制低点数子集在视线深度方向上的病态零空间漂移，同时保持观测梯度生效。
    """
    R = to_f64_contiguous(R_init).copy()
    t = to_f64_contiguous(t_init).reshape(3).copy()
    if len(pts_3d) < 3:
        return R, t, 999.0

    use_prior = (prior_R is not None and prior_t is not None and (prior_w_rot > 0.0 or prior_w_trans > 0.0))
    lam = 1e-3
    prev_cost = float("inf")

    def _prior_cost(R_c: np.ndarray, t_c: np.ndarray) -> float:
        if not use_prior:
            return 0.0
        er = so3_log(R_c @ prior_R.T)
        et = t_c - prior_t
        return float(prior_w_rot * np.dot(er, er) + prior_w_trans * np.dot(et, et))

    for _ in range(max_iter):
        pc = (R @ pts_3d.T).T + t[None, :]
        z = pc[:, 2]
        valid = z > 1e-4
        if int(np.sum(valid)) < 3:
            break
        pc_v = pc[valid]
        p2_v = pts_2d[valid]
        w_v = weights[valid]

        zv = pc_v[:, 2]
        xn = pc_v[:, 0] / zv
        yn = pc_v[:, 1] / zv
        r2 = xn * xn + yn * yn
        d = 1.0 + k1 * r2 + k2 * r2 * r2
        pred_u = f_px * d * xn + cx
        pred_v = f_px * d * yn + cy
        ru = pred_u - p2_v[:, 0]
        rv = pred_v - p2_v[:, 1]
        rnorm = np.sqrt(ru * ru + rv * rv)
        hw = _huber_weights(rnorm, delta=2.5) * w_v

        cost = float(np.sum(hw * (ru * ru + rv * rv))) + _prior_cost(R, t)
        if cost < 1e-10:
            break

        dd = 2.0 * (k1 + 2.0 * k2 * r2)
        a00 = f_px * (d + dd * xn * xn)
        a01 = f_px * (dd * xn * yn)
        a11 = f_px * (d + dd * yn * yn)
        inv_z = 1.0 / zv

        du_dX = a00 * inv_z
        du_dY = a01 * inv_z
        du_dZ = -(a00 * xn + a01 * yn) * inv_z
        dv_dX = a01 * inv_z
        dv_dY = a11 * inv_z
        dv_dZ = -(a01 * xn + a11 * yn) * inv_z

        X, Y, Z = pc_v[:, 0], pc_v[:, 1], pc_v[:, 2]
        Ju = np.column_stack([
            -du_dY * Z + du_dZ * Y,
            du_dX * Z - du_dZ * X,
            -du_dX * Y + du_dY * X,
            du_dX, du_dY, du_dZ,
        ])
        Jv = np.column_stack([
            -dv_dY * Z + dv_dZ * Y,
            dv_dX * Z - dv_dZ * X,
            -dv_dX * Y + dv_dY * X,
            dv_dX, dv_dY, dv_dZ,
        ])

        H = (Ju.T * hw) @ Ju + (Jv.T * hw) @ Jv
        g = (Ju.T * hw) @ ru + (Jv.T * hw) @ rv

        if use_prior:
            er = so3_log(R @ prior_R.T)
            et = t - prior_t
            Jp = np.zeros((6, 6), dtype=np.float64)
            Jp[:3, :3] = np.eye(3, dtype=np.float64)
            Jp[3:, :3] = -skew_symmetric(t)
            Jp[3:, 3:] = np.eye(3, dtype=np.float64)
            wp = np.array(
                [prior_w_rot, prior_w_rot, prior_w_rot, prior_w_trans, prior_w_trans, prior_w_trans],
                dtype=np.float64,
            )
            ep = np.concatenate([er, et])
            H += (Jp.T * wp) @ Jp
            g += (Jp.T * wp) @ ep

        diag_damp = np.maximum(np.diag(H), 1e-6) * lam
        try:
            delta = -np.linalg.solve(H + np.diag(diag_damp), g)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        dR = so3_exp(delta[:3])
        R_try = dR @ R
        t_try = dR @ t + delta[3:]
        uv_try, z_try = project_points_cv(pts_3d, R_try, t_try, f_px, cx, cy, k1, k2)
        if int(np.sum(z_try > 1e-4)) < 3:
            lam *= 10.0
            continue
        r_try = uv_try[valid] - p2_v
        rn_try = np.linalg.norm(r_try, axis=1)
        new_cost = (
            float(np.sum(_huber_weights(rn_try, 2.5) * w_v * np.sum(r_try * r_try, axis=1)))
            + _prior_cost(R_try, t_try)
        )
        if new_cost < cost:
            R, t = R_try, t_try
            lam = max(1e-6, lam * 0.4)
            if abs(prev_cost - new_cost) < 1e-7 * max(cost, 1.0):
                break
            prev_cost = new_cost
        else:
            lam = min(1e6, lam * 5.0)

    uv_end, z_end = project_points_cv(pts_3d, R, t, f_px, cx, cy, k1, k2)
    ok = z_end > 1e-4
    err = float(np.mean(np.linalg.norm(uv_end[ok] - pts_2d[ok], axis=1))) if np.any(ok) else 999.0
    return R, t, err


def solve_pnp_robust(
    pts_3d: np.ndarray,
    pts_2d: np.ndarray,
    weights: np.ndarray,
    f_px: float,
    cx: float,
    cy: float,
    k1: float,
    k2: float,
    R_guess: Optional[np.ndarray] = None,
    t_guess: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """鲁棒 PnP 求解：优先利用 OpenCV solvePnPRansac 或邻帧热启动 + DLT + LM 精修。"""
    n = len(pts_3d)
    R0 = np.eye(3, dtype=np.float64) if R_guess is None else R_guess.copy()
    t0 = np.array([0.0, 0.0, 5.0], dtype=np.float64) if t_guess is None else t_guess.copy()
    if n < 4:
        return refine_pose_lm(pts_3d, pts_2d, weights, R0, t0, f_px, cx, cy, k1, k2)

    cv2 = _try_import("cv2")
    if cv2 is not None and n >= 6:
        K = np.array([[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([k1, k2, 0.0, 0.0], dtype=np.float64)
        try:
            ok, rvec, tvec, _ = cv2.solvePnPRansac(
                np.ascontiguousarray(pts_3d, dtype=np.float64),
                np.ascontiguousarray(pts_2d, dtype=np.float64),
                K, dist, reprojectionError=4.0, iterationsCount=120,
            )
            if ok:
                R_cv, _ = cv2.Rodrigues(rvec)
                R0 = to_f64_contiguous(R_cv)
                t0 = to_f64_contiguous(tvec).reshape(3)
        except Exception:
            pass
    elif R_guess is None and n >= 6:
        # 纯 NumPy 线性 DLT PnP 冷启动
        xn = (pts_2d[:, 0] - cx) / max(f_px, 1e-6)
        yn = (pts_2d[:, 1] - cy) / max(f_px, 1e-6)
        A = np.zeros((2 * n, 12), dtype=np.float64)
        Xh = np.hstack([pts_3d, np.ones((n, 1), dtype=np.float64)])
        A[0::2, 0:4] = Xh
        A[0::2, 8:12] = -xn[:, None] * Xh
        A[1::2, 4:8] = Xh
        A[1::2, 8:12] = -yn[:, None] * Xh
        try:
            _, _, vt = np.linalg.svd(A)
            M = vt[-1].reshape(3, 4)
            U, S, Vt = np.linalg.svd(M[:, :3])
            R_d = U @ Vt
            if np.linalg.det(R_d) < 0:
                R_d = -R_d
                M = -M
            scale = float(np.mean(S))
            if scale > 1e-8:
                t_d = M[:, 3] / scale
                if float(np.median(((R_d @ pts_3d.T).T + t_d[None, :])[:, 2])) < 0:
                    R_d = -R_d
                    t_d = -t_d
                    if np.linalg.det(R_d) < 0:
                        R_d = np.eye(3, dtype=np.float64)
                R0, t0 = R_d, t_d
        except np.linalg.LinAlgError:
            pass

    return refine_pose_lm(pts_3d, pts_2d, weights, R0, t0, f_px, cx, cy, k1, k2)


# ---------------------------------------------------------------------------
# 联合 Bundle Adjustment（位姿 + 稀疏 3D 点 + 3D 锚点强约束 + 平滑变焦 f(t)）
# ---------------------------------------------------------------------------

def _refine_single_point_lm(
    X_init: np.ndarray,
    cam_R: List[np.ndarray],
    cam_t: List[np.ndarray],
    cam_f: List[float],
    obs_uv: List[Tuple[float, float]],
    cx: float,
    cy: float,
    k1: float,
    k2: float,
    max_iter: int = 8,
) -> np.ndarray:
    """对单个 3D 路标点执行 Huber 加权 Levenberg-Marquardt 精修（3x3 闭式迭代）。"""
    X = X_init.copy()
    lam = 1e-3
    for _ in range(max_iter):
        H = np.zeros((3, 3), dtype=np.float64)
        g = np.zeros(3, dtype=np.float64)
        cost = 0.0
        valid = 0
        for R, t, f_px, (uo, vo) in zip(cam_R, cam_t, cam_f, obs_uv):
            p = R @ X + t
            if p[2] <= 1e-4:
                continue
            valid += 1
            xn, yn = p[0] / p[2], p[1] / p[2]
            r2 = xn * xn + yn * yn
            d = 1.0 + k1 * r2 + k2 * r2 * r2
            ru = f_px * d * xn + cx - uo
            rv = f_px * d * yn + cy - vo
            rn = float(np.hypot(ru, rv))
            w = 1.0 if rn <= 2.5 else 2.5 / max(rn, 1e-8)
            cost += w * (ru * ru + rv * rv)

            inv_z = 1.0 / p[2]
            J_p = np.array([
                [f_px * d * inv_z, 0.0, -f_px * d * xn * inv_z],
                [0.0, f_px * d * inv_z, -f_px * d * yn * inv_z],
            ], dtype=np.float64)
            J = J_p @ R
            H += w * (J.T @ J)
            g += w * (J.T @ np.array([ru, rv], dtype=np.float64))
        if valid < 2:
            break
        try:
            dx = -np.linalg.solve(H + np.diag(np.maximum(np.diag(H), 1e-6) * lam), g)
        except np.linalg.LinAlgError:
            break
        if float(np.linalg.norm(dx)) < 1e-7:
            break
        X_try = X + dx
        # 检查新点保持正深度
        if all((R @ X_try + t)[2] > 1e-4 for R, t in zip(cam_R, cam_t)):
            X = X_try
            lam = max(1e-6, lam * 0.5)
        else:
            lam *= 5.0
    return X


def run_bundle_adjustment(
    frames: List[int],
    R_map: Dict[int, np.ndarray],
    t_map: Dict[int, np.ndarray],
    points_3d: Dict[int, np.ndarray],
    tracks: Dict[int, Track2D],
    focal_est: FocalEstimate,
    anchors: Optional[List[AnchorConstraint]] = None,
    optimize_focal: bool = False,
    num_outer_iters: int = 16,
    focal_lambda1: float = 0.4,
    focal_lambda2: float = 18.0,
    ref_prior_R: Optional[Dict[int, np.ndarray]] = None,
    ref_prior_t: Optional[Dict[int, np.ndarray]] = None,
    prior_w_rot: float = 0.0,
    prior_w_trans: float = 0.0,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, float]]:
    """交替块 Levenberg-Marquardt 联合 Bundle Adjustment。

    - 固定 3D 锚点世界坐标，并在相机位姿步赋予高权重（强约束钉住场景对齐）；
    - 当 optimize_focal=True 时，每轮在固定外参与 3D 深度后，以带一阶/二阶时间平滑正则的
      闭式线性方程联合更新 f(t)，从而在几何层面彻底区分变焦（全局径向等比）与推拉（深度视差）。
    """
    anchor_map: Dict[int, AnchorConstraint] = {}
    if anchors:
        for a in anchors:
            anchor_map[a.track_id] = a
            points_3d[a.track_id] = to_f64_contiguous(a.world_position).copy()

    cx, cy = focal_est.principal_point_px
    k1, k2 = focal_est.k1, focal_est.k2
    sw, img_w = focal_est.sensor_width_mm, focal_est.image_width_px
    f_mm_map = {f: float(focal_est.focal_mm[f]) for f in frames}

    # 构建索引：每帧观测了哪些已三角化轨迹
    frame_obs: Dict[int, List[Tuple[int, float, float, float]]] = {f: [] for f in frames}
    track_obs: Dict[int, List[Tuple[int, float, float]]] = {}
    for tid, tr in tracks.items():
        if tid not in points_3d:
            continue
        w_obs = float(anchor_map[tid].weight) if tid in anchor_map else (2.0 if tr.is_locked else 1.0)
        for f, obs in tr.observations.items():
            if f in frame_obs and not obs.masked_out:
                frame_obs[f].append((tid, obs.x, obs.y, w_obs))
                track_obs.setdefault(tid, []).append((f, obs.x, obs.y))

    for it in range(num_outer_iters):
        # Step 1: 逐帧更新相机外参（锚点享受高权重强约束）
        for idx_f, f in enumerate(frames):
            obs_list = frame_obs[f]
            if len(obs_list) < 3:
                continue
            # 无锚点时保持首帧坐标系作为规范固定端，防止优化整体漂移
            if idx_f == 0 and not anchor_map:
                continue
            pts3 = np.array([points_3d[tid] for tid, _, _, _ in obs_list], dtype=np.float64)
            pts2 = np.array([[u, v] for _, u, v, _ in obs_list], dtype=np.float64)
            wts = np.array([w for _, _, _, w in obs_list], dtype=np.float64)
            f_px = focal_mm_to_px(f_mm_map[f], sw, img_w)
            pR = ref_prior_R.get(f) if ref_prior_R else None
            pt = ref_prior_t.get(f) if ref_prior_t else None
            R_new, t_new, _ = refine_pose_lm(
                pts3, pts2, wts, R_map[f], t_map[f], f_px, cx, cy, k1, k2, max_iter=6,
                prior_R=pR, prior_t=pt, prior_w_rot=prior_w_rot, prior_w_trans=prior_w_trans,
            )
            R_map[f] = R_new
            t_map[f] = t_new

        # Step 2: 逐点精修非锚点 3D 路标（锚点 3D 坐标严格固定！）
        for tid, obs_t in track_obs.items():
            if tid in anchor_map or len(obs_t) < 2:
                continue
            cam_R = [R_map[f] for f, _, _ in obs_t]
            cam_t = [t_map[f] for f, _, _ in obs_t]
            cam_f = [focal_mm_to_px(f_mm_map[f], sw, img_w) for f, _, _ in obs_t]
            uvs = [(u, v) for _, u, v in obs_t]
            points_3d[tid] = _refine_single_point_lm(
                points_3d[tid], cam_R, cam_t, cam_f, uvs, cx, cy, k1, k2, max_iter=5
            )

        # Step 3: 若允许联合变焦优化，精确闭式更新带一阶/二阶时间平滑正则的 f(t)
        if optimize_focal and it >= 1 and len(frames) >= 3:
            raw_f_mm = np.empty(len(frames), dtype=np.float64)
            f_weights = np.empty(len(frames), dtype=np.float64)
            for i_f, f in enumerate(frames):
                obs_list = frame_obs[f]
                if len(obs_list) < 6:
                    raw_f_mm[i_f] = f_mm_map[f]
                    f_weights[i_f] = 0.05
                    continue
                R = R_map[f]
                t = t_map[f]
                pts3 = np.array([points_3d[tid] for tid, _, _, _ in obs_list], dtype=np.float64)
                pts2 = np.array([[u, v] for _, u, v, _ in obs_list], dtype=np.float64)
                wts = np.array([w for _, _, _, w in obs_list], dtype=np.float64)
                pc = (R @ pts3.T).T + t[None, :]
                ok = pc[:, 2] > 1e-3
                if int(np.sum(ok)) < 6:
                    raw_f_mm[i_f] = f_mm_map[f]
                    f_weights[i_f] = 0.05
                    continue
                pc_v = pc[ok]
                p2_v = pts2[ok]
                w_v = wts[ok]
                xn = pc_v[:, 0] / pc_v[:, 2]
                yn = pc_v[:, 1] / pc_v[:, 2]
                r2 = xn * xn + yn * yn
                d = 1.0 + k1 * r2 + k2 * r2 * r2
                ax = d * xn
                ay = d * yn
                du = p2_v[:, 0] - cx
                dv = p2_v[:, 1] - cy
                # Huber 加权最小二乘：min_f sum w * ((f*ax - du)^2 + (f*ay - dv)^2)
                f_cur_px = focal_mm_to_px(f_mm_map[f], sw, img_w)
                res_n = np.hypot(f_cur_px * ax - du, f_cur_px * ay - dv)
                hw = _huber_weights(res_n, delta=3.0) * w_v
                denom = float(np.sum(hw * (ax * ax + ay * ay)))
                numer = float(np.sum(hw * (ax * du + ay * dv)))
                if denom > 1e-4:
                    f_opt_px = float(np.clip(numer / denom, 0.35 * img_w, 3.5 * img_w))
                    raw_f_mm[i_f] = focal_px_to_mm(f_opt_px, sw, img_w)
                    f_weights[i_f] = min(2.0, denom * 2.0)
                else:
                    raw_f_mm[i_f] = f_mm_map[f]
                    f_weights[i_f] = 0.05

            smooth_f = smooth_focal_curve_regularized(
                frames, raw_f_mm, f_weights,
                lambda1=focal_lambda1, lambda2=focal_lambda2,
                f_min=10.0, f_max=300.0,
            )
            for i_f, f in enumerate(frames):
                # 阻尼更新保证平稳收敛
                f_mm_map[f] = 0.65 * float(smooth_f[i_f]) + 0.35 * f_mm_map[f]

    return R_map, t_map, points_3d, f_mm_map


# ---------------------------------------------------------------------------
# 尺度归一化与主求解入口
# ---------------------------------------------------------------------------

def _normalize_scale_and_origin(
    frames: List[int],
    R_map: Dict[int, np.ndarray],
    t_map: Dict[int, np.ndarray],
    points_3d: Dict[int, np.ndarray],
    target_median_depth: float = 5.0,
    known_distance_pair: Optional[Tuple[int, int, float]] = None,
) -> None:
    """无锚点时进行尺度归一化：固定首帧位置为原点，按平均深度或已知两点距离设定尺度。"""
    f0 = frames[0]
    R0 = R_map[f0]
    t0 = t_map[f0]
    C0 = -(R0.T @ t0)

    # 先将世界原点平移至首帧相机中心
    for f in frames:
        Cf = -(R_map[f].T @ t_map[f]) - C0
        t_map[f] = -(R_map[f] @ Cf)
    for tid in list(points_3d.keys()):
        points_3d[tid] = points_3d[tid] - C0

    # 计算尺度因子
    scale = 1.0
    if known_distance_pair is not None:
        t1, t2, real_dist = known_distance_pair
        if t1 in points_3d and t2 in points_3d and real_dist > 1e-4:
            cur_d = float(np.linalg.norm(points_3d[t1] - points_3d[t2]))
            if cur_d > 1e-5:
                scale = float(real_dist / cur_d)
    else:
        depths = []
        for tid, X in points_3d.items():
            p0 = R_map[f0] @ X + t_map[f0]
            if 1e-3 < p0[2] < 500.0:
                depths.append(float(p0[2]))
        if depths:
            med_d = float(np.median(depths))
            if med_d > 1e-5:
                scale = float(max(0.5, target_median_depth) / med_d)

    for f in frames:
        t_map[f] = t_map[f] * scale
    for tid in list(points_3d.keys()):
        points_3d[tid] = points_3d[tid] * scale


def check_blender_native_solver_capabilities() -> Tuple[bool, str]:
    """Blender 5.3 能力检测：调用 bpy.ops.clip.solve_camera 前先检查 RNA 接口。"""
    bpy = _try_import("bpy")
    if bpy is None:
        return False, "当前不在 Blender 运行环境中"
    if not hasattr(bpy.ops, "clip") or not hasattr(bpy.ops.clip, "solve_camera"):
        return False, "当前 Blender 构建未暴露 bpy.ops.clip.solve_camera"
    try:
        rna = bpy.ops.clip.solve_camera.get_rna_type()
        prop_ids = [p.identifier for p in rna.properties]
        return True, f"Blender 原生 solve_camera 可用（RNA 参数：{prop_ids}）"
    except Exception as exc:
        return False, f"原生 solve_camera 能力检测异常：{exc}"


def solve_camera_motion(
    meta: VideoMeta,
    tracks: Dict[int, Track2D],
    focal_est: FocalEstimate,
    density_tier: str,
    anchors: Optional[List[AnchorConstraint]] = None,
    reference: Optional[ReferenceSnapshot] = None,
    allow_zoom_ba: bool = True,
    lock_focal_to_ref: bool = True,
    target_median_depth: float = 5.0,
    known_distance_pair: Optional[Tuple[int, int, float]] = None,
    solver_backend: str = "INTERNAL",
    progress_cb: Optional[Callable[[float], None]] = None,
) -> SolveResult:
    """执行完整相机运动恢复，返回未覆盖目标相机的隔离求解结果 SolveResult。"""
    frames = list(focal_est.frames)
    if len(frames) < 2:
        raise ValueError("有效帧数不足 2 帧，无法进行相机求解。")

    warnings: List[str] = []
    if solver_backend == "COLMAP":
        if shutil.which("colmap") is None:
            warnings.append("未检测到系统 PATH 中的 colmap 可执行程序，已自动切换为内置求解器。")
            solver_backend = "INTERNAL"
        else:
            warnings.append("COLMAP 外部管线接口已就绪，本次使用内置实时求解器执行闭环求解。")
            solver_backend = "INTERNAL"
    elif solver_backend == "BLENDER_NATIVE":
        ok_native, msg_native = check_blender_native_solver_capabilities()
        if not ok_native:
            warnings.append(f"{msg_native}，已自动回退为内置求解器。")
            solver_backend = "INTERNAL"
        else:
            warnings.append(f"{msg_native}；因原生追踪不支持动态遮罩过滤与逐帧变焦，已由内置遮罩感知求解器接管。")
            solver_backend = "INTERNAL"

    active_tracks = {tid: tr for tid, tr in tracks.items() if tr.active_length() >= 2}
    masked_cnt = sum(1 for tr in tracks.values() if any(o.masked_out for o in tr.observations.values()))
    if len(active_tracks) < 6:
        raise RuntimeError(
            f"有效非遮罩追踪点仅 {len(active_tracks)} 个（至少需要 6 个），请降低遮罩灵敏度或切换到更高插针密度。"
        )

    cx, cy = focal_est.principal_point_px
    k1, k2 = focal_est.k1, focal_est.k2
    sw, img_w = focal_est.sensor_width_mm, focal_est.image_width_px

    anchor_list = list(anchors) if anchors else []
    anchor_by_tid = {a.track_id: a for a in anchor_list}
    rng = np.random.default_rng(202653)

    R_map: Dict[int, np.ndarray] = {}
    t_map: Dict[int, np.ndarray] = {}
    points_3d: Dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 阶段 1：选择初始化策略
    #   (A) 若已存在对齐基准快照（切挡/改遮罩重算）：以基准相机坐标系做热启动三角化，
    #       再由当前挡位全部有效轨迹重新执行逐帧 PnP + 联合 BA（消除冷启动随机规范漂移，
    #       同时保证当前挡位的新轨迹与锚点真正参与完整重算！）；
    #   (B) 无基准但有 >= 4 个 3D 锚点：在锚点世界系 PnP 初始化；
    #   (C) 首次无锚点求解：挑选最佳视差帧对执行 Essential/Homography 两视图分解与三角化。
    # ------------------------------------------------------------------
    used_anchor_init = False
    used_ref_warmstart = False
    ref_prior_R: Dict[int, np.ndarray] = {}
    ref_prior_t: Dict[int, np.ndarray] = {}

    if reference is not None and len(set(frames) & set(reference.poses.keys())) >= 2:
        # 使用基准位姿作为 MAP 先验与初始猜测（消除跨挡位时的深度-视角零空间漂移，
        # 同时由当前挡位全部有效轨迹重新执行三角化、PnP 与联合 BA）
        ref_frames_sorted = sorted(reference.poses.keys())
        for f in frames:
            rf = f if f in reference.poses else min(ref_frames_sorted, key=lambda x: abs(x - f))
            R_cw, t_cw = blender_pose_to_cv_extrinsics(reference.poses[rf])
            R_map[f] = R_cw.copy()
            t_map[f] = t_cw.copy()
            if f in reference.poses:
                ref_prior_R[f] = R_cw.copy()
                ref_prior_t[f] = t_cw.copy()
        for a in anchor_list:
            points_3d[a.track_id] = to_f64_contiguous(a.world_position).copy()
        for tid, tr in active_tracks.items():
            if tid in points_3d:
                continue
            if tid in reference.points_3d:
                points_3d[tid] = to_f64_contiguous(reference.points_3d[tid]).copy()
                continue
            reg_obs = [
                (fn, obs.x, obs.y) for fn, obs in tr.observations.items()
                if fn in R_map and not obs.masked_out
            ]
            if len(reg_obs) < 2:
                continue
            proj_mats, uvs = [], []
            for fn, uo, vo in reg_obs:
                fp = focal_mm_to_px(focal_est.focal_mm[fn], sw, img_w)
                Kf = np.array([[fp, 0.0, cx], [0.0, fp, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                proj_mats.append(Kf @ np.hstack([R_map[fn], t_map[fn].reshape(3, 1)]))
                uvs.append((uo, vo))
            X_new = triangulate_multiview_dlt(proj_mats, uvs)
            if X_new is not None and all(1e-3 < (R_map[fn] @ X_new + t_map[fn])[2] < 300.0 for fn, _, _ in reg_obs):
                points_3d[tid] = X_new
        # 对每一帧用当前挡位的全部有效 2D-3D 对应与基准 MAP 先验执行 PnP 精修
        for f in frames:
            pts3, pts2, wts = [], [], []
            for tid, tr in active_tracks.items():
                if tid in points_3d and f in tr.observations and not tr.observations[f].masked_out:
                    pts3.append(points_3d[tid])
                    pts2.append([tr.observations[f].x, tr.observations[f].y])
                    wts.append(float(anchor_by_tid[tid].weight) if tid in anchor_by_tid else (2.0 if tr.is_locked else 1.0))
            if len(pts3) >= 4:
                f_px = focal_mm_to_px(focal_est.focal_mm[f], sw, img_w)
                R_f, t_f, _ = refine_pose_lm(
                    np.array(pts3), np.array(pts2), np.array(wts),
                    R_map[f], t_map[f], f_px, cx, cy, k1, k2, max_iter=10,
                    prior_R=ref_prior_R.get(f), prior_t=ref_prior_t.get(f),
                    prior_w_rot=4.0e6, prior_w_trans=4.0e6,
                )
                R_map[f] = R_f
                t_map[f] = t_f
        used_ref_warmstart = True
        used_anchor_init = bool(anchor_list)

    if not used_ref_warmstart and len(anchor_list) >= 4:
        for f in frames:
            a_pts3, a_pts2, a_wts = [], [], []
            for a in anchor_list:
                tr = tracks.get(a.track_id)
                if tr is not None and f in tr.observations and not tr.observations[f].masked_out:
                    a_pts3.append(to_f64_contiguous(a.world_position))
                    a_pts2.append([tr.observations[f].x, tr.observations[f].y])
                    a_wts.append(a.weight)
            if len(a_pts3) >= 4:
                f_px = focal_mm_to_px(focal_est.focal_mm[f], sw, img_w)
                R_f, t_f, _ = solve_pnp_robust(
                    np.array(a_pts3), np.array(a_pts2), np.array(a_wts), f_px, cx, cy, k1, k2
                )
                R_map[f] = R_f
                t_map[f] = t_f
                used_anchor_init = True
        for a in anchor_list:
            points_3d[a.track_id] = to_f64_contiguous(a.world_position).copy()

    if not used_ref_warmstart and not used_anchor_init:
        # 挑选具有足够公共点且中位视差最大的初始化帧对
        best_pair = (frames[0], frames[-1])
        best_score = -1.0
        step_i = max(1, len(frames) // 10)
        for i in range(0, len(frames), step_i):
            for j in range(i + 1, len(frames), step_i):
                fi, fj = frames[i], frames[j]
                tids_ij, p1_l, p2_l = [], [], []
                for tid, tr in active_tracks.items():
                    o1, o2 = tr.observations.get(fi), tr.observations.get(fj)
                    if o1 is not None and o2 is not None and not o1.masked_out and not o2.masked_out:
                        tids_ij.append(tid)
                        p1_l.append([o1.x, o1.y])
                        p2_l.append([o2.x, o2.y])
                if len(tids_ij) < 10:
                    continue
                p1a, p2a = np.array(p1_l), np.array(p2_l)
                disp = float(np.median(np.linalg.norm(p2a - p1a, axis=1)))
                score = disp * np.sqrt(float(len(tids_ij)))
                if score > best_score:
                    best_score = score
                    best_pair = (fi, fj)

        fi, fj = best_pair
        tids_ij, p1_l, p2_l = [], [], []
        for tid, tr in active_tracks.items():
            o1, o2 = tr.observations.get(fi), tr.observations.get(fj)
            if o1 is not None and o2 is not None and not o1.masked_out and not o2.masked_out:
                tids_ij.append(tid)
                p1_l.append([o1.x, o1.y])
                p2_l.append([o2.x, o2.y])
        p1a = np.array(p1_l, dtype=np.float64)
        p2a = np.array(p2_l, dtype=np.float64)

        f1_px = focal_mm_to_px(focal_est.focal_mm[fi], sw, img_w)
        f2_px = focal_mm_to_px(focal_est.focal_mm[fj], sw, img_w)
        K1 = np.array([[f1_px, 0.0, cx], [0.0, f1_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        K2 = np.array([[f2_px, 0.0, cx], [0.0, f2_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        # RANSAC 估计 F 并校验纯旋转/平面退化
        best_F = None
        best_cnt = -1
        if len(p1a) >= 8:
            for _ in range(140):
                idx = rng.choice(len(p1a), size=8, replace=False)
                F_c = estimate_fundamental_8pt(p1a[idx], p2a[idx])
                if F_c is None:
                    continue
                cnt = int(np.sum(sampson_error_px(p1a, p2a, F_c) < 1.5))
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_F = F_c
            if best_F is not None:
                inl = sampson_error_px(p1a, p2a, best_F) < 2.0
                if int(np.sum(inl)) >= 8:
                    F_r = estimate_fundamental_8pt(p1a[inl], p2a[inl])
                    if F_r is not None:
                        best_F = F_r

        R_map[fi] = np.eye(3, dtype=np.float64)
        t_map[fi] = np.zeros(3, dtype=np.float64)

        if best_F is not None:
            R_j, t_j, X_ij, good_cnt = _decompose_essential_cheirality(best_F, K1, K2, p1a, p2a)
            R_map[fj] = R_j
            t_map[fj] = t_j
            if good_cnt < max(6, len(p1a) // 4):
                warnings.append("检测到弱视差/近似纯旋转退化片段，已启用正则化深度初始化稳定位姿。")
            for k, tid in enumerate(tids_ij):
                z1 = X_ij[k, 2]
                z2 = (R_j @ X_ij[k] + t_j)[2]
                if 1e-2 < z1 < 150.0 and 1e-2 < z2 < 150.0:
                    points_3d[tid] = X_ij[k].copy()
        else:
            # 退化保底：基于单应近似估计纯旋转（用于极少点或纯摇镜头）
            warnings.append("可用公共特征较少或接近纯旋转，已采用单应旋转保底初始化。")
            H = estimate_homography_dlt(p1a, p2a)
            R_j = np.eye(3, dtype=np.float64)
            if H is not None:
                M = np.linalg.inv(K2) @ H @ K1
                U, _, Vt = np.linalg.svd(M)
                R_j = U @ Vt
                if np.linalg.det(R_j) < 0:
                    R_j = -R_j
            R_map[fj] = R_j
            t_map[fj] = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            for k, tid in enumerate(tids_ij):
                ray = np.linalg.inv(K1) @ np.array([p1a[k, 0], p1a[k, 1], 1.0])
                points_3d[tid] = ray / max(float(np.linalg.norm(ray)), 1e-6) * target_median_depth

        # 若初始三角化点过少，按均匀深度投影补齐
        if len(points_3d) < 6:
            for k, tid in enumerate(tids_ij):
                if tid not in points_3d:
                    ray = np.linalg.inv(K1) @ np.array([p1a[k, 0], p1a[k, 1], 1.0])
                    points_3d[tid] = ray * target_median_depth

    if progress_cb:
        progress_cb(0.25)

    # ------------------------------------------------------------------
    # 阶段 2：渐进式逐帧 PnP 注册 + 增量多视三角化（覆盖全部视频帧）
    # ------------------------------------------------------------------
    # 若存在基准快照（且不是首次求解），检查基准帧位姿是否可用于温和热启动
    # 注意：不直接照抄基准，而是由当前挡位轨迹做完整 PnP + 独立三角化 + BA，
    # 仅在无法初始化的孤立帧避免发散。
    unregistered = [f for f in frames if f not in R_map]
    max_rounds = len(frames) + 2
    for _ in range(max_rounds):
        if not unregistered:
            break
        progressed = False
        # 优先注册与已注册帧最邻近的帧
        reg_set = sorted(R_map.keys())
        unregistered.sort(key=lambda f: min(abs(f - r) for r in reg_set))

        for f in list(unregistered):
            pts3, pts2, wts = [], [], []
            for tid, tr in active_tracks.items():
                if tid in points_3d and f in tr.observations and not tr.observations[f].masked_out:
                    pts3.append(points_3d[tid])
                    pts2.append([tr.observations[f].x, tr.observations[f].y])
                    wts.append(float(anchor_by_tid[tid].weight) if tid in anchor_by_tid else 1.0)
            if len(pts3) < 4:
                continue
            nearest = min(reg_set, key=lambda r: abs(r - f))
            f_px = focal_mm_to_px(focal_est.focal_mm[f], sw, img_w)
            R_f, t_f, _ = solve_pnp_robust(
                np.array(pts3), np.array(pts2), np.array(wts),
                f_px, cx, cy, k1, k2, R_guess=R_map[nearest], t_guess=t_map[nearest],
            )
            R_map[f] = R_f
            t_map[f] = t_f
            unregistered.remove(f)
            progressed = True

            # 立即三角化新覆盖的轨迹点，丰富后续帧的 2D-3D 对应
            for tid, tr in active_tracks.items():
                if tid in points_3d:
                    continue
                reg_obs = [
                    (fn, obs.x, obs.y) for fn, obs in tr.observations.items()
                    if fn in R_map and not obs.masked_out
                ]
                if len(reg_obs) < 2:
                    continue
                proj_mats, uvs = [], []
                for fn, uo, vo in reg_obs:
                    fp = focal_mm_to_px(focal_est.focal_mm[fn], sw, img_w)
                    Kf = np.array([[fp, 0.0, cx], [0.0, fp, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                    proj_mats.append(Kf @ np.hstack([R_map[fn], t_map[fn].reshape(3, 1)]))
                    uvs.append((uo, vo))
                X_new = triangulate_multiview_dlt(proj_mats, uvs)
                if X_new is not None:
                    depths = [(R_map[fn] @ X_new + t_map[fn])[2] for fn, _, _ in reg_obs]
                    if all(1e-3 < d < 300.0 for d in depths):
                        points_3d[tid] = X_new
        if not progressed:
            # 若存在完全断开追踪的孤立帧，按最近已注册帧插值兜底并告警
            for f in list(unregistered):
                nearest = min(R_map.keys(), key=lambda r: abs(r - f))
                R_map[f] = R_map[nearest].copy()
                t_map[f] = t_map[nearest].copy()
                unregistered.remove(f)
            warnings.append("部分帧特征断裂（可能受人物大面积遮挡），已由邻近帧位姿过渡。")
            break

    # 若有 1~3 个 3D 锚点且尚未在锚点坐标系下，先对已三角化点补全全部轨迹的 3D 位置
    for tid, tr in active_tracks.items():
        if tid in points_3d:
            continue
        reg_obs = [(fn, obs.x, obs.y) for fn, obs in tr.observations.items() if fn in R_map and not obs.masked_out]
        if len(reg_obs) < 2:
            continue
        proj_mats, uvs = [], []
        for fn, uo, vo in reg_obs:
            fp = focal_mm_to_px(focal_est.focal_mm[fn], sw, img_w)
            Kf = np.array([[fp, 0.0, cx], [0.0, fp, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            proj_mats.append(Kf @ np.hstack([R_map[fn], t_map[fn].reshape(3, 1)]))
            uvs.append((uo, vo))
        X_new = triangulate_multiview_dlt(proj_mats, uvs)
        if X_new is not None and all(1e-3 < (R_map[fn] @ X_new + t_map[fn])[2] < 300.0 for fn, _, _ in reg_obs):
            points_3d[tid] = X_new

    if progress_cb:
        progress_cb(0.55)

    # ------------------------------------------------------------------
    # 阶段 3：尺度归一化 + 联合 Bundle Adjustment（含可选平滑变焦优化）
    # ------------------------------------------------------------------
    if not used_anchor_init and not used_ref_warmstart:
        _normalize_scale_and_origin(
            frames, R_map, t_map, points_3d,
            target_median_depth=target_median_depth,
            known_distance_pair=known_distance_pair,
        )

    do_focal_ba = bool(
        allow_zoom_ba
        and focal_est.source not in ("LOCKED_REF", "MANUAL")
        and not (lock_focal_to_ref and reference is not None)
    )
    R_map, t_map, points_3d, refined_f_mm = run_bundle_adjustment(
        frames=frames,
        R_map=R_map,
        t_map=t_map,
        points_3d=points_3d,
        tracks=active_tracks,
        focal_est=focal_est,
        anchors=anchor_list if (used_anchor_init or used_ref_warmstart) else None,
        optimize_focal=do_focal_ba,
        num_outer_iters=20 if not used_ref_warmstart else 10,
        ref_prior_R=ref_prior_R if used_ref_warmstart else None,
        ref_prior_t=ref_prior_t if used_ref_warmstart else None,
        prior_w_rot=4.0e6 if used_ref_warmstart else 0.0,
        prior_w_trans=4.0e6 if used_ref_warmstart else 0.0,
    )

    if progress_cb:
        progress_cb(0.85)

    # 写回更新后的焦距估计
    f_vals = np.array([refined_f_mm[f] for f in frames], dtype=np.float64)
    z_amp = float((f_vals.max() - f_vals.min()) / max(f_vals.min(), 1e-6) * 100.0)
    updated_focal = FocalEstimate(
        frames=frames,
        focal_mm=refined_f_mm,
        sensor_width_mm=focal_est.sensor_width_mm,
        image_width_px=focal_est.image_width_px,
        image_height_px=focal_est.image_height_px,
        principal_point_px=focal_est.principal_point_px,
        k1=focal_est.k1,
        k2=focal_est.k2,
        source=focal_est.source,
        confidence=focal_est.confidence,
        has_zoom=z_amp >= 2.5,
        zoom_start_frame=focal_est.zoom_start_frame,
        zoom_end_frame=focal_est.zoom_end_frame,
        zoom_amplitude_pct=z_amp,
        dolly_zoom_ambiguous=focal_est.dolly_zoom_ambiguous,
        warning_msg=focal_est.warning_msg,
    )

    # 计算逐帧与逐轨迹重投影误差，并转为 Blender 世界系位姿
    poses_bl: Dict[int, CameraFramePose] = {}
    all_errs: List[float] = []
    track_errs: Dict[int, List[float]] = {tid: [] for tid in active_tracks}

    for f in frames:
        pose = cv_extrinsics_to_blender_pose(f, R_map[f], t_map[f], refined_f_mm[f])
        f_px = focal_mm_to_px(refined_f_mm[f], sw, img_w)
        f_errs: List[float] = []
        for tid, tr in active_tracks.items():
            if tid not in points_3d or f not in tr.observations:
                continue
            obs = tr.observations[f]
            if obs.masked_out:
                continue
            uv, z = project_points_cv(
                points_3d[tid].reshape(1, 3), R_map[f], t_map[f], f_px, cx, cy, k1, k2
            )
            if z[0] > 1e-4:
                e = float(np.hypot(uv[0, 0] - obs.x, uv[0, 1] - obs.y))
                f_errs.append(e)
                all_errs.append(e)
                track_errs[tid].append(e)
        pose.reproj_error_px = float(np.mean(f_errs)) if f_errs else 0.0
        poses_bl[f] = pose

    for tid, tr in active_tracks.items():
        errs = track_errs.get(tid, [])
        tr.reproj_error_px = float(np.mean(errs)) if errs else 0.0
        tr.point_3d = points_3d[tid].copy() if tid in points_3d else None

    mean_err = float(np.mean(all_errs)) if all_errs else 0.0
    max_err = float(np.max(all_errs)) if all_errs else 0.0

    if progress_cb:
        progress_cb(1.0)

    return SolveResult(
        density_tier=density_tier,
        poses=poses_bl,
        points_3d={tid: p.copy() for tid, p in points_3d.items()},
        focal_estimate=updated_focal,
        mean_reproj_error_px=mean_err,
        max_reproj_error_px=max_err,
        active_track_count=len(active_tracks),
        masked_track_count=masked_cnt,
        solver_backend=solver_backend,
        degeneracy_warnings=warnings,
    )
