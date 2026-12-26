# -*- coding: utf-8 -*-
"""对齐基准快照、3D 锚点强约束、Sim(3) 相似变换配准与容差自动回退模块。

核心数学推导（加权 Umeyama Sim(3) 配准）：
给定新求解坐标系中的点集 P = {p_i} 与基准坐标系中的对应点集 Q = {q_i}（含公共帧相机中心与
高权重 3D 场景锚点），以及正权重 w_i（sum w_i = 1），求相似变换 (s > 0, R ∈ SO(3), t ∈ R^3)
使加权平方误差极小：
    min_{s, R, t}  sum_i w_i || s R p_i + t - q_i ||^2

闭式解：
1. 加权质心：mu_p = sum w_i p_i，mu_q = sum w_i q_i；
2. 去中心化：p'_i = p_i - mu_p，q'_i = q_i - mu_q，源方差 sigma_p^2 = sum w_i ||p'_i||^2；
3. 交叉协方差：Sigma = sum w_i q'_i (p'_i)^T = U D V^T（SVD 分解）；
4. 保证右手纯旋转（无镜像反射）：
       S = diag(1, 1, det(U V^T))
       R = U S V^T ∈ SO(3)
5. 最优统一尺度与平移：
       s = trace(D S) / sigma_p^2
       t = mu_q - s R mu_p

退化处理（共线/纯旋转轨迹）：
当点集中心退化为 1D 共线或纯定点旋转（sigma_2 / sigma_1 < 0.02）时，仅凭相机中心无法唯一确定
绕轨迹轴的翻滚角，此时改用公共帧相机朝向矩阵的 SO(3) Procrustes 平均求解 R：
    M = sum_f R_ref_f R_new_f^T = U D V^T  =>  R = U diag(1, 1, det(U V^T)) V^T
再闭式求解 1D 最优尺度 s 与平移 t，彻底杜绝奇异退化。

容差与回退保护：
默认容差：位置偏差 <= 2.0 mm、旋转偏差 <= 0.2°、锚点重投影误差 <= 1.0 px、焦距偏差 <= 1.0%。
任一项超差即发出明确中文告警并自动回退到基准解，绝不让坏解破坏已对齐 3D 场景！
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from .camera_solve import (
    blender_pose_to_cv_extrinsics,
    cv_extrinsics_to_blender_pose,
    project_points_cv,
    run_bundle_adjustment,
)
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
from .focal_estimation import focal_mm_to_px


def create_reference_snapshot(
    solve_res: SolveResult,
    frame_start: int,
    frame_end: int,
    frame_step: int,
    anchors: Optional[List[AnchorConstraint]] = None,
) -> ReferenceSnapshot:
    """固化当前求解为对齐基准快照（深拷贝所有位姿、焦距与 3D 锚点）。"""
    fe = solve_res.focal_estimate
    focal_copy = FocalEstimate(
        frames=list(fe.frames),
        focal_mm={k: float(v) for k, v in fe.focal_mm.items()},
        sensor_width_mm=fe.sensor_width_mm,
        image_width_px=fe.image_width_px,
        image_height_px=fe.image_height_px,
        principal_point_px=fe.principal_point_px,
        k1=fe.k1,
        k2=fe.k2,
        source=fe.source,
        confidence=fe.confidence,
        has_zoom=fe.has_zoom,
        zoom_start_frame=fe.zoom_start_frame,
        zoom_end_frame=fe.zoom_end_frame,
        zoom_amplitude_pct=fe.zoom_amplitude_pct,
        dolly_zoom_ambiguous=fe.dolly_zoom_ambiguous,
        warning_msg=fe.warning_msg,
    )
    anchor_copies = [
        AnchorConstraint(
            anchor_id=a.anchor_id,
            object_name=a.object_name,
            track_id=a.track_id,
            world_position=to_f64_contiguous(a.world_position).copy(),
            weight=float(a.weight),
        )
        for a in (anchors or [])
    ]
    return ReferenceSnapshot(
        poses={f: p.copy() for f, p in solve_res.poses.items()},
        points_3d={tid: to_f64_contiguous(pt).copy() for tid, pt in solve_res.points_3d.items()},
        focal_estimate=focal_copy,
        frame_start=int(frame_start),
        frame_end=int(frame_end),
        frame_step=int(frame_step),
        anchors=anchor_copies,
        density_tier=solve_res.density_tier,
    )


def rotation_geodesic_error_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """计算两个 SO(3) 旋转矩阵之间的测地夹角（度）。"""
    tr = float(np.trace(R1.T @ R2))
    cos_theta = float(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def estimate_weighted_sim3(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    weights: np.ndarray,
    src_rots: Optional[List[np.ndarray]] = None,
    dst_rots: Optional[List[np.ndarray]] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """加权 Umeyama Sim(3) 闭式求解，含共线/纯旋转退化保护。返回 (s, R, t)。"""
    P = to_f64_contiguous(src_pts)
    Q = to_f64_contiguous(dst_pts)
    w = to_f64_contiguous(weights).reshape(-1)
    w = np.maximum(w, 1e-8)
    w = w / float(np.sum(w))

    mu_p = np.sum(P * w[:, None], axis=0)
    mu_q = np.sum(Q * w[:, None], axis=0)
    Pc = P - mu_p[None, :]
    Qc = Q - mu_q[None, :]

    sigma_p2 = float(np.sum(w * np.sum(Pc * Pc, axis=1)))
    # 判断点云是否退化为纯旋转或共线 1D 分布
    cov_p = (Pc.T * w) @ Pc
    eigvals = np.sort(np.linalg.eigvalsh(cov_p))[::-1]
    degenerate_3d = (sigma_p2 < 1e-8) or (eigvals[1] < max(1e-8, eigvals[0] * 1e-3))

    if not degenerate_3d and len(P) >= 3:
        Sigma = (Qc.T * w) @ Pc
        U, D, Vt = np.linalg.svd(Sigma)
        S = np.eye(3, dtype=np.float64)
        if np.linalg.det(U @ Vt) < 0.0:
            S[2, 2] = -1.0
        R = U @ S @ Vt
        s = float(np.sum(D * np.diag(S)) / max(sigma_p2, 1e-12))
        s = float(max(s, 1e-6))
        t = mu_q - s * (R @ mu_p)
        return s, to_f64_contiguous(R), to_f64_contiguous(t)

    # 退化分支（纯旋转或 1D 共线平移）：用相机姿态 Procrustes 精确求 R
    if src_rots and dst_rots and len(src_rots) == len(dst_rots):
        M = np.zeros((3, 3), dtype=np.float64)
        for Rs, Rd in zip(src_rots, dst_rots):
            M += to_f64_contiguous(Rd) @ to_f64_contiguous(Rs).T
        U, _, Vt = np.linalg.svd(M)
        S = np.eye(3, dtype=np.float64)
        if np.linalg.det(U @ Vt) < 0.0:
            S[2, 2] = -1.0
        R = U @ S @ Vt
    else:
        R = np.eye(3, dtype=np.float64)

    if sigma_p2 > 1e-8:
        num = float(np.sum(w * np.sum(Qc * (R @ Pc.T).T, axis=1)))
        s = float(max(1e-6, num / sigma_p2))
    else:
        s = 1.0
    t = mu_q - s * (R @ mu_p)
    return s, to_f64_contiguous(R), to_f64_contiguous(t)


def apply_sim3_to_solve(solve_res: SolveResult, s: float, R: np.ndarray, t: np.ndarray) -> None:
    """将 Sim(3) 相似变换原地施加到 SolveResult 的全部相机位姿与 3D 稀疏点云。"""
    for f, pose in solve_res.poses.items():
        pose.location = to_f64_contiguous(s * (R @ pose.location) + t)
        pose.rotation_mat = to_f64_contiguous(R @ pose.rotation_mat)
    for tid in list(solve_res.points_3d.keys()):
        solve_res.points_3d[tid] = to_f64_contiguous(s * (R @ solve_res.points_3d[tid]) + t)


def evaluate_anchor_reprojection_error(
    solve_res: SolveResult,
    tracks: Dict[int, Track2D],
    anchors: List[AnchorConstraint],
) -> float:
    """计算 3D 锚点在全部有效观测帧上的最大/平均重投影误差（像素）。"""
    if not anchors:
        return 0.0
    fe = solve_res.focal_estimate
    cx, cy = fe.principal_point_px
    errs: List[float] = []
    for a in anchors:
        tr = tracks.get(a.track_id)
        if tr is None:
            continue
        Xw = to_f64_contiguous(a.world_position).reshape(1, 3)
        for f, obs in tr.observations.items():
            if obs.masked_out or f not in solve_res.poses:
                continue
            pose = solve_res.poses[f]
            R_cw, t_cw = blender_pose_to_cv_extrinsics(pose)
            f_px = focal_mm_to_px(pose.focal_mm, fe.sensor_width_mm, fe.image_width_px)
            uv, z = project_points_cv(Xw, R_cw, t_cw, f_px, cx, cy, fe.k1, fe.k2)
            if z[0] > 1e-4:
                errs.append(float(np.hypot(uv[0, 0] - obs.x, uv[0, 1] - obs.y)))
    return float(np.mean(errs)) if errs else 0.0


def align_solve_to_reference(
    new_solve: SolveResult,
    reference: Optional[ReferenceSnapshot],
    tracks: Dict[int, Track2D],
    anchors: Optional[List[AnchorConstraint]] = None,
    tol_pos_mm: float = 2.0,
    tol_rot_deg: float = 0.2,
    tol_anchor_px: float = 1.0,
    tol_focal_pct: float = 1.0,
    auto_rollback: bool = True,
    refine_with_anchors: bool = True,
) -> Tuple[SolveResult, AlignmentReport]:
    """将新解通过 Sim(3) 配准回对齐基准，并校验容差；超差时告警并自动回退基准解。"""
    active_anchors = list(anchors) if anchors is not None else (
        list(reference.anchors) if reference is not None else []
    )
    if reference is None:
        anchor_err = evaluate_anchor_reprojection_error(new_solve, tracks, active_anchors)
        return new_solve, AlignmentReport(
            aligned=False,
            within_tolerance=True,
            rolled_back=False,
            anchor_reproj_err_px=anchor_err,
            message="尚未设置对齐基准（建议点击「设为对齐基准」以锁定后续挡位切换对齐度）。",
        )

    common_frames = sorted(set(new_solve.poses.keys()) & set(reference.poses.keys()))
    if not common_frames:
        report = AlignmentReport(
            aligned=False,
            within_tolerance=False,
            rolled_back=auto_rollback,
            message="新解与对齐基准无公共帧，无法执行 Sim(3) 配准，已自动回退基准解。",
        )
        return (_rollback_to_reference(new_solve, reference) if auto_rollback else new_solve), report

    # 1) 收集公共帧相机中心 + 公共 3D 锚点（锚点赋予高权重）
    src_pts: List[np.ndarray] = []
    dst_pts: List[np.ndarray] = []
    wts: List[float] = []
    src_rots: List[np.ndarray] = []
    dst_rots: List[np.ndarray] = []

    for f in common_frames:
        src_pts.append(new_solve.poses[f].location)
        dst_pts.append(reference.poses[f].location)
        wts.append(1.0)
        src_rots.append(new_solve.poses[f].rotation_mat)
        dst_rots.append(reference.poses[f].rotation_mat)

    for a in active_anchors:
        if a.track_id in new_solve.points_3d:
            src_pts.append(new_solve.points_3d[a.track_id])
            dst_pts.append(to_f64_contiguous(a.world_position))
            wts.append(float(max(10.0, a.weight)))

    s, R, t = estimate_weighted_sim3(
        np.array(src_pts), np.array(dst_pts), np.array(wts), src_rots, dst_rots
    )
    apply_sim3_to_solve(new_solve, s, R, t)

    # 2) 若存在 3D 锚点约束，在配准后的世界系中用锚点固定项 + 基准先验做一次快速锚定精修
    if refine_with_anchors and active_anchors:
        frames_all = sorted(new_solve.poses.keys())
        R_cv_map: Dict[int, np.ndarray] = {}
        t_cv_map: Dict[int, np.ndarray] = {}
        ref_pR: Dict[int, np.ndarray] = {}
        ref_pt: Dict[int, np.ndarray] = {}
        for f in frames_all:
            R_cw, t_cw = blender_pose_to_cv_extrinsics(new_solve.poses[f])
            R_cv_map[f] = R_cw
            t_cv_map[f] = t_cw
            if f in reference.poses:
                rR, rt = blender_pose_to_cv_extrinsics(reference.poses[f])
                ref_pR[f] = rR
                ref_pt[f] = rt
        R_cv_map, t_cv_map, pts_ref, _ = run_bundle_adjustment(
            frames=frames_all,
            R_map=R_cv_map,
            t_map=t_cv_map,
            points_3d=new_solve.points_3d,
            tracks=tracks,
            focal_est=new_solve.focal_estimate,
            anchors=active_anchors,
            optimize_focal=False,
            num_outer_iters=5,
            ref_prior_R=ref_pR,
            ref_prior_t=ref_pt,
            prior_w_rot=4.0e6,
            prior_w_trans=4.0e6,
        )
        for f in frames_all:
            new_solve.poses[f] = cv_extrinsics_to_blender_pose(
                f, R_cv_map[f], t_cv_map[f], new_solve.poses[f].focal_mm
            )
        new_solve.points_3d = pts_ref

    # 3) 计算全部对齐偏差指标
    pos_errs_mm: List[float] = []
    rot_errs_deg: List[float] = []
    focal_errs_pct: List[float] = []

    for f in common_frames:
        p_new = new_solve.poses[f]
        p_ref = reference.poses[f]
        pos_errs_mm.append(float(np.linalg.norm(p_new.location - p_ref.location) * 1000.0))
        rot_errs_deg.append(rotation_geodesic_error_deg(p_new.rotation_mat, p_ref.rotation_mat))
        f_ref = max(float(p_ref.focal_mm), 1e-6)
        focal_errs_pct.append(abs(float(p_new.focal_mm) - f_ref) / f_ref * 100.0)

    mean_pos = float(np.mean(pos_errs_mm))
    max_pos = float(np.max(pos_errs_mm))
    mean_rot = float(np.mean(rot_errs_deg))
    max_rot = float(np.max(rot_errs_deg))
    max_focal_pct = float(np.max(focal_errs_pct))
    anchor_err_px = evaluate_anchor_reprojection_error(new_solve, tracks, active_anchors)

    violations: List[str] = []
    if max_pos > tol_pos_mm:
        violations.append(f"最大位置偏差 {max_pos:.2f} mm > 容差 {tol_pos_mm:.2f} mm")
    if max_rot > tol_rot_deg:
        violations.append(f"最大旋转偏差 {max_rot:.3f}° > 容差 {tol_rot_deg:.3f}°")
    if active_anchors and anchor_err_px > tol_anchor_px:
        violations.append(f"锚点重投影误差 {anchor_err_px:.2f} px > 容差 {tol_anchor_px:.2f} px")
    if max_focal_pct > tol_focal_pct:
        violations.append(f"最大焦距偏差 {max_focal_pct:.2f}% > 容差 {tol_focal_pct:.2f}%")

    within_tol = len(violations) == 0
    rolled_back = False
    final_solve = new_solve

    if not within_tol and auto_rollback:
        rolled_back = True
        final_solve = _rollback_to_reference(new_solve, reference)
        msg = (
            "对齐容差超标（" + "；".join(violations) + "），已自动回退至对齐基准解以保护 3D 场景对齐！"
        )
    elif within_tol:
        msg = (
            f"Sim(3) 配准通过（s={s:.4f}）：最大位姿偏差 {max_pos:.2f} mm / {max_rot:.3f}°，"
            f"锚点误差 {anchor_err_px:.2f} px，焦距偏差 {max_focal_pct:.2f}%。"
        )
    else:
        msg = "对齐容差超标（" + "；".join(violations) + "），当前已关闭自动回退，请谨慎核验后再应用。"

    report = AlignmentReport(
        aligned=True,
        within_tolerance=within_tol,
        rolled_back=rolled_back,
        sim3_scale=float(s),
        sim3_rotation=R,
        sim3_translation=t,
        mean_pos_err_mm=mean_pos,
        max_pos_err_mm=max_pos,
        mean_rot_err_deg=mean_rot,
        max_rot_err_deg=max_rot,
        anchor_reproj_err_px=anchor_err_px,
        max_focal_err_pct=max_focal_pct,
        message=msg,
    )
    return final_solve, report


def _rollback_to_reference(new_solve: SolveResult, reference: ReferenceSnapshot) -> SolveResult:
    """构造回退至基准位姿与基准焦距的隔离结果（保留当前挡位标记以便 UI 提示）。"""
    fe = reference.focal_estimate
    focal_copy = FocalEstimate(
        frames=list(fe.frames),
        focal_mm={k: float(v) for k, v in fe.focal_mm.items()},
        sensor_width_mm=fe.sensor_width_mm,
        image_width_px=fe.image_width_px,
        image_height_px=fe.image_height_px,
        principal_point_px=fe.principal_point_px,
        k1=fe.k1,
        k2=fe.k2,
        source="LOCKED_REF",
        confidence=fe.confidence,
        has_zoom=fe.has_zoom,
        zoom_start_frame=fe.zoom_start_frame,
        zoom_end_frame=fe.zoom_end_frame,
        zoom_amplitude_pct=fe.zoom_amplitude_pct,
        dolly_zoom_ambiguous=fe.dolly_zoom_ambiguous,
        warning_msg="因超差已回退基准焦距与位姿。",
    )
    return SolveResult(
        density_tier=new_solve.density_tier,
        poses={f: p.copy() for f, p in reference.poses.items()},
        points_3d={tid: pt.copy() for tid, pt in reference.points_3d.items()},
        focal_estimate=focal_copy,
        mean_reproj_error_px=new_solve.mean_reproj_error_px,
        max_reproj_error_px=new_solve.max_reproj_error_px,
        active_track_count=new_solve.active_track_count,
        masked_track_count=new_solve.masked_track_count,
        solver_backend=new_solve.solver_backend,
        degeneracy_warnings=list(new_solve.degeneracy_warnings) + ["对齐超差，已自动回退到基准解。"],
    )
