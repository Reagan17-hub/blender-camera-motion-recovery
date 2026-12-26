# -*- coding: utf-8 -*-
"""特征点检测、双向金字塔光流追踪与动态遮罩联动模块。

特性：
1. 纯 NumPy 实现 Shi-Tomasi 角点响应 + 向量化 3 层金字塔双向 Lucas-Kanade 追踪，
   当 OpenCV 可用时自动启用 cv2.goodFeaturesToTrack / cv2.calcOpticalFlowPyrLK 加速。
2. 严格联动动态遮罩：
   - 遮罩区域（mask > 0）禁止生成任何新追踪点；
   - 已落入遮罩的观测点标记 masked_out=True，在求解中自动排除；
   - 锁定点（is_locked）与 3D 锚点（is_anchor）绝不被遮罩自动删除，若锚点落入遮罩则
     汇总告警 ID 交由 UI 弹窗让用户确认。
3. 支持增量补点（保留全部现有轨迹 ID、历史观测、锁定与锚点状态），专用于插针密度增挡。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from .deps_and_state import (
    AnchorConstraint,
    DynamicMaskResult,
    Track2D,
    TrackObservation,
    _try_import,
)
from .dynamic_mask import _box_filter_2d, _resize_nn


# ---------------------------------------------------------------------------
# Shi-Tomasi 角点检测（纯 NumPy + OpenCV 加速）
# ---------------------------------------------------------------------------

def _shi_tomasi_response_np(gray: np.ndarray, block_radius: int = 2) -> np.ndarray:
    """纯 NumPy 计算 Shi-Tomasi 最小特征值响应 lambda_min。"""
    img = gray.astype(np.float32) / 255.0
    ix = np.zeros_like(img)
    iy = np.zeros_like(img)
    ix[:, 1:-1] = 0.5 * (img[:, 2:] - img[:, :-2])
    iy[1:-1, :] = 0.5 * (img[2:, :] - img[:-2, :])
    sxx = _box_filter_2d(ix * ix, block_radius)
    syy = _box_filter_2d(iy * iy, block_radius)
    sxy = _box_filter_2d(ix * iy, block_radius)
    tr = sxx + syy
    disc = np.sqrt(np.maximum(0.0, (sxx - syy) ** 2 + 4.0 * sxy * sxy))
    lam_min = 0.5 * (tr - disc)
    return np.ascontiguousarray(lam_min, dtype=np.float32)


def detect_features_in_unmasked(
    gray: np.ndarray,
    mask: Optional[np.ndarray],
    max_corners: int,
    min_distance: float = 14.0,
    existing_pts: Optional[np.ndarray] = None,
    grid_rows: int = 6,
    grid_cols: int = 8,
    quality_level: float = 0.015,
) -> List[Tuple[float, float, float]]:
    """在非遮罩区域检测空间分布均匀的特征点，返回 [(x, y, response), ...]。"""
    h, w = gray.shape
    border = max(8, int(min(h, w) * 0.02))
    valid_mask = np.ones((h, w), dtype=np.uint8)
    valid_mask[:border, :] = 0
    valid_mask[h - border:, :] = 0
    valid_mask[:, :border] = 0
    valid_mask[:, w - border:] = 0
    if mask is not None and mask.shape == (h, w):
        valid_mask = np.bitwise_and(valid_mask, (mask == 0).astype(np.uint8))

    if int(valid_mask.sum()) < 64 or max_corners <= 0:
        return []

    candidates: List[Tuple[float, float, float]] = []
    cv2 = _try_import("cv2")
    if cv2 is not None:
        raw = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=max(max_corners * 4, 240),
            qualityLevel=max(1e-4, quality_level),
            minDistance=max(4.0, min_distance * 0.7),
            mask=(valid_mask * 255).astype(np.uint8),
            blockSize=5,
        )
        if raw is not None:
            pts = raw.reshape(-1, 2)
            resp = _shi_tomasi_response_np(gray, 2)
            for px, py in pts:
                ix = int(np.clip(round(px), 0, w - 1))
                iy = int(np.clip(round(py), 0, h - 1))
                if valid_mask[iy, ix] > 0:
                    candidates.append((float(px), float(py), float(resp[iy, ix])))
    else:
        resp = _shi_tomasi_response_np(gray, 2)
        resp *= valid_mask.astype(np.float32)
        max_r = float(resp.max())
        if max_r <= 1e-6:
            return []
        thresh = max_r * max(1e-4, quality_level)
        # 3x3 局部极大值抑制（全向量化）
        c = resp[1:-1, 1:-1]
        is_peak = (
            (c > thresh)
            & (c >= resp[:-2, :-2]) & (c >= resp[:-2, 1:-1]) & (c >= resp[:-2, 2:])
            & (c >= resp[1:-1, :-2]) & (c >= resp[1:-1, 2:])
            & (c >= resp[2:, :-2]) & (c >= resp[2:, 1:-1]) & (c >= resp[2:, 2:])
        )
        py_arr, px_arr = np.where(is_peak)
        py_arr = py_arr + 1
        px_arr = px_arr + 1
        vals = resp[py_arr, px_arr]
        order = np.argsort(-vals)[: max(max_corners * 6, 600)]
        for k in order.tolist():
            candidates.append((float(px_arr[k]), float(py_arr[k]), float(vals[k])))

    if not candidates:
        return []

    # 统计每个空间网格中已有特征数量，按「覆盖最少网格优先」做轮转选取
    cell_h = max(1.0, float(h) / float(grid_rows))
    cell_w = max(1.0, float(w) / float(grid_cols))
    cell_counts = np.zeros((grid_rows, grid_cols), dtype=np.int32)
    occupied: List[Tuple[float, float]] = []

    if existing_pts is not None and len(existing_pts) > 0:
        for ex, ey in existing_pts:
            occupied.append((float(ex), float(ey)))
            gr = min(grid_rows - 1, max(0, int(ey / cell_h)))
            gc = min(grid_cols - 1, max(0, int(ex / cell_w)))
            cell_counts[gr, gc] += 1

    buckets: Dict[Tuple[int, int], List[Tuple[float, float, float]]] = {}
    for x, y, r in candidates:
        gr = min(grid_rows - 1, max(0, int(y / cell_h)))
        gc = min(grid_cols - 1, max(0, int(x / cell_w)))
        buckets.setdefault((gr, gc), []).append((x, y, r))
    for k in buckets:
        buckets[k].sort(key=lambda item: -item[2])

    min_d2 = float(min_distance * min_distance)
    selected: List[Tuple[float, float, float]] = []

    while len(selected) < max_corners:
        # 找出当前点数最少且还有候选的网格
        avail_cells = [c for c, lst in buckets.items() if lst]
        if not avail_cells:
            break
        avail_cells.sort(key=lambda c: (int(cell_counts[c[0], c[1]]), -buckets[c][0][2]))
        picked_any = False
        for cell in avail_cells:
            if len(selected) >= max_corners:
                break
            lst = buckets[cell]
            while lst:
                x, y, r = lst.pop(0)
                too_close = False
                for ox, oy in occupied:
                    if (x - ox) ** 2 + (y - oy) ** 2 < min_d2:
                        too_close = True
                        break
                if not too_close:
                    selected.append((x, y, r))
                    occupied.append((x, y))
                    cell_counts[cell[0], cell[1]] += 1
                    picked_any = True
                    break
        if not picked_any:
            break

    return selected


# ---------------------------------------------------------------------------
# 向量化 3 层金字塔双向 Lucas-Kanade 稀疏追踪（纯 NumPy + OpenCV 加速）
# ---------------------------------------------------------------------------

def _build_pyramid(gray: np.ndarray, levels: int = 3) -> List[np.ndarray]:
    pyr = [gray.astype(np.float32) / 255.0]
    for _ in range(1, levels):
        prev = pyr[-1]
        nh, nw = max(16, prev.shape[0] // 2), max(16, prev.shape[1] // 2)
        pyr.append(_resize_nn(_box_filter_2d(prev, 1), nh, nw))
    return pyr


def _bilinear_sample_patches(
    img: np.ndarray, xs: np.ndarray, ys: np.ndarray
) -> np.ndarray:
    """向量化双线性采样，输入 xs/ys 形状 (N, M)，返回 (N, M) float32。"""
    h, w = img.shape
    xc = np.clip(xs, 0.0, float(w - 1.001))
    yc = np.clip(ys, 0.0, float(h - 1.001))
    x0 = xc.astype(np.int32)
    y0 = yc.astype(np.int32)
    fx = xc - x0
    fy = yc - y0
    return (
        img[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + img[y0, x0 + 1] * fx * (1.0 - fy)
        + img[y0 + 1, x0] * (1.0 - fx) * fy
        + img[y0 + 1, x0 + 1] * fx * fy
    )


def _lk_forward_np(
    pyr1: List[np.ndarray],
    pyr2: List[np.ndarray],
    pts1: np.ndarray,
    win_radius: int = 5,
    max_iter: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """向量化金字塔 Lucas-Kanade 单向光流追踪。"""
    n = len(pts1)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.bool_)

    levels = len(pyr1)
    scale_top = float(2 ** (levels - 1))
    cur = pts1.astype(np.float64) / scale_top
    status = np.ones((n,), dtype=np.bool_)

    offs = np.arange(-win_radius, win_radius + 1, dtype=np.float32)
    oy, ox = np.meshgrid(offs, offs, indexing="ij")
    ox_f = ox.ravel()[None, :]  # (1, M)
    oy_f = oy.ravel()[None, :]  # (1, M)

    for lvl in range(levels - 1, -1, -1):
        i1 = pyr1[lvl]
        i2 = pyr2[lvl]
        lh, lw = i1.shape
        s = float(2 ** lvl)
        p1_l = pts1.astype(np.float64) / s
        if lvl < levels - 1:
            cur = cur * 2.0

        ix = np.zeros_like(i1)
        iy = np.zeros_like(i1)
        ix[:, 1:-1] = 0.5 * (i1[:, 2:] - i1[:, :-2])
        iy[1:-1, :] = 0.5 * (i1[2:, :] - i1[:-2, :])

        px1 = p1_l[:, 0:1].astype(np.float32) + ox_f
        py1 = p1_l[:, 1:2].astype(np.float32) + oy_f
        t_patch = _bilinear_sample_patches(i1, px1, py1)
        gx = _bilinear_sample_patches(ix, px1, py1)
        gy = _bilinear_sample_patches(iy, px1, py1)

        sxx = np.sum(gx * gx, axis=1) + 1e-4
        syy = np.sum(gy * gy, axis=1) + 1e-4
        sxy = np.sum(gx * gy, axis=1)
        det = sxx * syy - sxy * sxy
        good_det = det > 1e-7
        det_safe = np.where(good_det, det, 1.0)

        for _ in range(max_iter):
            px2 = cur[:, 0:1].astype(np.float32) + ox_f
            py2 = cur[:, 1:2].astype(np.float32) + oy_f
            w_patch = _bilinear_sample_patches(i2, px2, py2)
            diff = w_patch - t_patch
            b1 = -np.sum(gx * diff, axis=1)
            b2 = -np.sum(gy * diff, axis=1)
            du = (syy * b1 - sxy * b2) / det_safe
            dv = (-sxy * b1 + sxx * b2) / det_safe
            du = np.where(good_det, np.clip(du, -4.0, 4.0), 0.0)
            dv = np.where(good_det, np.clip(dv, -4.0, 4.0), 0.0)
            cur[:, 0] += du
            cur[:, 1] += dv
            if float(np.max(np.abs(du) + np.abs(dv))) < 0.02:
                break

        in_bounds = (
            (cur[:, 0] >= win_radius) & (cur[:, 0] < lw - win_radius - 1)
            & (cur[:, 1] >= win_radius) & (cur[:, 1] < lh - win_radius - 1)
            & good_det
        )
        status &= in_bounds

    # 归一化互相关（NCC）相似度检验，剔除遮挡漂移点
    i1_0 = pyr1[0]
    i2_0 = pyr2[0]
    p1_x = pts1[:, 0:1].astype(np.float32) + ox_f
    p1_y = pts1[:, 1:2].astype(np.float32) + oy_f
    p2_x = cur[:, 0:1].astype(np.float32) + ox_f
    p2_y = cur[:, 1:2].astype(np.float32) + oy_f
    a = _bilinear_sample_patches(i1_0, p1_x, p1_y)
    b = _bilinear_sample_patches(i2_0, p2_x, p2_y)
    a0 = a - a.mean(axis=1, keepdims=True)
    b0 = b - b.mean(axis=1, keepdims=True)
    ncc = np.sum(a0 * b0, axis=1) / (
        np.sqrt(np.sum(a0 * a0, axis=1) * np.sum(b0 * b0, axis=1)) + 1e-6
    )
    status &= (ncc > 0.65)
    return cur, status


def track_points_bidirectional(
    gray1: np.ndarray,
    gray2: np.ndarray,
    pts1: np.ndarray,
    fb_thresh_px: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """双向光流一致性追踪（前向 t1->t2 与后向 t2->t1 闭环校验）。"""
    if len(pts1) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.bool_)

    cv2 = _try_import("cv2")
    if cv2 is not None:
        p0 = np.ascontiguousarray(pts1.reshape(-1, 1, 2), dtype=np.float32)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(
            gray1, gray2, p0, None, winSize=(15, 15), maxLevel=3
        )
        p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(
            gray2, gray1, p1, None, winSize=(15, 15), maxLevel=3
        )
        fb_err = np.linalg.norm(
            p0.reshape(-1, 2) - p0_back.reshape(-1, 2), axis=1
        )
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < fb_thresh_px)
        h, w = gray2.shape
        pts2 = p1.reshape(-1, 2).astype(np.float64)
        ok &= (pts2[:, 0] >= 2) & (pts2[:, 0] < w - 2) & (pts2[:, 1] >= 2) & (pts2[:, 1] < h - 2)
        return pts2, ok

    pyr1 = _build_pyramid(gray1, 3)
    pyr2 = _build_pyramid(gray2, 3)
    pts2, st1 = _lk_forward_np(pyr1, pyr2, pts1)
    pts1_back, st2 = _lk_forward_np(pyr2, pyr1, pts2)
    fb_err = np.linalg.norm(pts1 - pts1_back, axis=1)
    ok = st1 & st2 & (fb_err < fb_thresh_px)
    return pts2, ok


# ---------------------------------------------------------------------------
# 遮罩与轨迹联动过滤（保护锁定点与 3D 锚点）
# ---------------------------------------------------------------------------

def apply_mask_to_tracks(
    tracks: Dict[int, Track2D],
    mask_result: Optional[DynamicMaskResult],
    anchors: Optional[List[AnchorConstraint]] = None,
) -> Tuple[int, List[str]]:
    """将生效遮罩应用到全部轨迹观测上，返回 (被遮罩排除轨迹数, 落入遮罩的锚点ID列表)。

    规则：
    - 遮罩内观测标记 obs.masked_out = True，求解器严格排除；
    - 锁定点与 3D 锚点永不被自动删除；若锚点在任意帧落入遮罩，则记录告警 ID 交用户确认。
    """
    if mask_result is None or mask_result.mode == "OFF":
        for tr in tracks.values():
            for obs in tr.observations.values():
                obs.masked_out = False
        if mask_result is not None:
            mask_result.excluded_track_count = 0
        return 0, []

    h, w = mask_result.height, mask_result.width
    anchor_by_tid: Dict[int, str] = {}
    if anchors:
        for a in anchors:
            anchor_by_tid[a.track_id] = a.anchor_id

    eff_cache: Dict[int, np.ndarray] = {}
    excluded_tracks = 0
    warned_anchors: List[str] = []

    for tid, tr in tracks.items():
        had_masked = False
        for f, obs in tr.observations.items():
            if f not in eff_cache:
                eff_cache[f] = mask_result.effective_mask(f)
            m = eff_cache[f]
            ix = int(np.clip(round(obs.x), 0, w - 1))
            iy = int(np.clip(round(obs.y), 0, h - 1))
            in_mask = bool(m[iy, ix] > 0)
            if tr.is_anchor or tid in anchor_by_tid:
                # 锚点不被自动停用或删除，但若落入遮罩必须告警等待用户确认
                obs.masked_out = False
                if in_mask:
                    aid = anchor_by_tid.get(tid, f"track_{tid}")
                    if aid not in warned_anchors:
                        warned_anchors.append(aid)
            elif tr.is_locked:
                # 锁定点受用户显式保护，仅在非锁定时自动排除
                obs.masked_out = False
            else:
                obs.masked_out = in_mask
                if in_mask:
                    had_masked = True
        if had_masked:
            excluded_tracks += 1

    mask_result.excluded_track_count = excluded_tracks
    return excluded_tracks, warned_anchors


# ---------------------------------------------------------------------------
# 全序列追踪与增量补点（保留所有已有 ID、锁定与锚点）
# ---------------------------------------------------------------------------

def _propagate_track_both_ways(
    frames_gray: Dict[int, np.ndarray],
    sorted_frames: List[int],
    seed_idx: int,
    seed_pts: List[Tuple[int, float, float]],
    tracks: Dict[int, Track2D],
    mask_result: Optional[DynamicMaskResult],
) -> None:
    """从 seed_idx 分别向前、向后追踪新种子轨迹，并标记遮罩状态。"""
    if not seed_pts:
        return
    h, w = frames_gray[sorted_frames[0]].shape

    def _run_dir(step_dir: int) -> None:
        active_ids = [item[0] for item in seed_pts]
        cur_pts = np.array([[item[1], item[2]] for item in seed_pts], dtype=np.float64)
        idx = seed_idx
        while 0 <= idx + step_dir < len(sorted_frames) and active_ids:
            f1 = sorted_frames[idx]
            f2 = sorted_frames[idx + step_dir]
            nxt_pts, ok = track_points_bidirectional(frames_gray[f1], frames_gray[f2], cur_pts)
            eff_m = mask_result.effective_mask(f2) if mask_result is not None else None
            next_ids: List[int] = []
            next_pts_list: List[List[float]] = []
            for i, tid in enumerate(active_ids):
                if not ok[i]:
                    continue
                x, y = float(nxt_pts[i, 0]), float(nxt_pts[i, 1])
                ix, iy = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
                in_mask = bool(eff_m[iy, ix] > 0) if eff_m is not None else False
                if in_mask and not tracks[tid].is_locked and not tracks[tid].is_anchor:
                    # 追踪点进入运动遮罩区域：记录 masked_out 并停止向遮罩内部延伸
                    tracks[tid].observations[f2] = TrackObservation(f2, x, y, 0.0, masked_out=True)
                    continue
                tracks[tid].observations[f2] = TrackObservation(f2, x, y, 0.0, masked_out=False)
                next_ids.append(tid)
                next_pts_list.append([x, y])
            active_ids = next_ids
            cur_pts = np.array(next_pts_list, dtype=np.float64) if next_pts_list else np.zeros((0, 2))
            idx += step_dir

    _run_dir(+1)
    _run_dir(-1)


def seed_additional_tracks(
    frames_gray: Dict[int, np.ndarray],
    tracks: Dict[int, Track2D],
    next_track_id: int,
    target_count: int,
    mask_result: Optional[DynamicMaskResult] = None,
    min_distance: float = 14.0,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Tuple[int, int]:
    """增量补点：严格保留全部已有轨迹 ID/历史/锁定/锚点，仅在非遮罩覆盖不足区补点。

    返回 (updated_next_track_id, newly_added_count)。
    """
    sorted_frames = sorted(frames_gray.keys())
    if len(sorted_frames) < 2:
        return next_track_id, 0

    current_active = sum(1 for tr in tracks.values() if tr.active_length() >= 2)
    need = max(0, int(target_count) - current_active)
    if need == 0:
        return next_track_id, 0

    # 选择多个均匀分布的关键播种帧（首帧、中段、后段），保证长短轨迹覆盖全时序
    num_seeds = min(len(sorted_frames), max(2, min(6, len(sorted_frames) // 5 + 1)))
    seed_indices = sorted(
        set(int(round(i * (len(sorted_frames) - 1) / max(num_seeds - 1, 1))) for i in range(num_seeds))
    )

    added_total = 0
    for s_pos, s_idx in enumerate(seed_indices):
        cur_active_now = sum(1 for tr in tracks.values() if tr.active_length() >= 2)
        rem = int(target_count) - cur_active_now
        if rem <= 0:
            break

        f = sorted_frames[s_idx]
        eff_m = mask_result.effective_mask(f) if mask_result is not None else None
        # 收集当前帧已有观测坐标，防止重复在已有轨迹处叠点
        exist_xy = [
            [obs.x, obs.y]
            for tr in tracks.values()
            if f in tr.observations and not tr.observations[f].masked_out
            for obs in (tr.observations[f],)
        ]
        exist_arr = np.array(exist_xy, dtype=np.float64) if exist_xy else None

        # 首帧允许一次补齐大部分目标，其余关键帧补足新进入画面与遮挡消退区
        quota = rem if s_pos == 0 else max(rem, int(np.ceil(rem * 1.3)))
        # 若特征偏稀，适当放宽最小间距与角点质量阈值（高档覆盖低纹理与边缘区）
        ql = 0.008 if target_count >= 150 else 0.015
        md = max(8.0, min_distance * (0.75 if target_count >= 150 else 1.0))

        corners = detect_features_in_unmasked(
            frames_gray[f], eff_m, max_corners=quota, min_distance=md,
            existing_pts=exist_arr, quality_level=ql,
        )
        if not corners:
            continue

        seed_batch: List[Tuple[int, float, float]] = []
        created_ids: List[int] = []
        for x, y, resp in corners:
            tid = next_track_id
            next_track_id += 1
            tr = Track2D(track_id=tid)
            tr.observations[f] = TrackObservation(f, x, y, resp, masked_out=False)
            tracks[tid] = tr
            seed_batch.append((tid, x, y))
            created_ids.append(tid)

        _propagate_track_both_ways(
            frames_gray, sorted_frames, s_idx, seed_batch, tracks, mask_result
        )

        # 移除无法跨帧追踪的 1 帧孤点（不触碰任何原有轨迹）
        for tid in created_ids:
            if tracks[tid].active_length() < 2:
                del tracks[tid]
            else:
                added_total += 1

        if progress_cb:
            progress_cb((s_pos + 1) / max(len(seed_indices), 1))

    # 更新每条轨迹的像素视差幅度统计
    for tr in tracks.values():
        af = tr.active_frames()
        if len(af) >= 2:
            pts = np.array([[tr.observations[fn].x, tr.observations[fn].y] for fn in af], dtype=np.float64)
            tr.parallax_px = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        else:
            tr.parallax_px = 0.0

    return next_track_id, added_total
