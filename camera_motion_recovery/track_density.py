# -*- coding: utf-8 -*-
"""三挡插针密度（低 / 中 / 高）管理与综合质量评分模块。

核心规范（最高优先级功能）：
1. 主界面只暴露三个固定枚举挡位：
   - LOW   「低」：默认目标 30 个追踪点（长轨迹、高置信度、空间均匀，用于快速试算）；
   - MEDIUM「中」：默认目标 80 个追踪点（默认挡，速度与精度平衡）；
   - HIGH  「高」：默认目标 180 个追踪点（覆盖低纹理与边缘，用于最终精修）。
   目标点数仅在「高级设置」中可微调。
2. 低 -> 中/高（增点）：
   严格保留全部现有轨迹 ID、关键帧观测、锁定点（Pin）与 3D 锚点，仅在非遮罩且覆盖不足
   的区域增量补点，绝不清空或重排已有轨迹。
3. 高 -> 中/低（减点）：
   按综合评分公式：
       S_i = 0.30 * L_norm + 0.25 * P_norm + 0.25 * (1 - E_norm) + 0.20 * D_norm
   结合空间网格轮转配额剔除低质量点，维持画面全域均匀覆盖，且锁定点与锚点永不删除。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from .deps_and_state import AnchorConstraint, DynamicMaskResult, Track2D
from .feature_tracking import apply_mask_to_tracks, seed_additional_tracks

DENSITY_ENUM_ITEMS = [
    ("LOW", "低", "目标约 30 个追踪点：仅保留长轨迹、高置信度、均匀分布点，快速预览与试算"),
    ("MEDIUM", "中", "目标约 80 个追踪点：平衡速度与精度（默认挡位）"),
    ("HIGH", "高", "目标约 180 个追踪点：覆盖低纹理与边缘区域，用于最终精细求解"),
]

TIER_LABEL_ZH = {"LOW": "低", "MEDIUM": "中", "HIGH": "高"}


@dataclass
class DensityTierReport:
    """挡位切换执行结果摘要。"""
    tier: str
    target_count: int
    actual_count: int
    locked_count: int
    anchor_count: int
    added_count: int
    pruned_count: int
    masked_excluded_count: int
    insufficient_features: bool
    warning_msg: str = ""


def resolve_target_count(
    tier: str, target_low: int = 30, target_medium: int = 80, target_high: int = 180
) -> int:
    """按挡位映射目标追踪点数（支持高级设置微调）。"""
    mapping = {
        "LOW": max(12, int(target_low)),
        "MEDIUM": max(20, int(target_medium)),
        "HIGH": max(40, int(target_high)),
    }
    return mapping.get(tier, int(target_medium))


def _track_mean_xy(tr: Track2D) -> Tuple[float, float]:
    af = tr.active_frames()
    if not af:
        all_obs = list(tr.observations.values())
        if not all_obs:
            return 0.0, 0.0
        return float(np.mean([o.x for o in all_obs])), float(np.mean([o.y for o in all_obs]))
    xs = [tr.observations[f].x for f in af]
    ys = [tr.observations[f].y for f in af]
    return float(np.mean(xs)), float(np.mean(ys))


def _score_tracks_for_pruning(
    tracks: Dict[int, Track2D],
    width: int,
    height: int,
    grid_rows: int = 5,
    grid_cols: int = 6,
) -> Dict[int, float]:
    """计算每条轨迹的综合质量评分 S_i ∈ [0, 1]。

    指标组成：
    - L_norm：有效轨迹长度（归一化到 [0,1]），权重 0.30；
    - P_norm：像素视差幅度（归一化到 [0,1]），权重 0.25；
    - 1 - E_norm：重投影精度（误差越小分越高），权重 0.25；
    - D_norm：空间分布稀缺度（所在网格点数越少，贡献越高），权重 0.20。
    """
    tids = list(tracks.keys())
    if not tids:
        return {}

    lengths = np.array([float(tracks[t].active_length()) for t in tids], dtype=np.float64)
    parallaxes = np.array([float(tracks[t].parallax_px) for t in tids], dtype=np.float64)
    errors = np.array([float(max(0.0, tracks[t].reproj_error_px)) for t in tids], dtype=np.float64)

    max_len = max(float(lengths.max()), 1.0)
    max_par = max(float(parallaxes.max()), 1.0)
    err_scale = max(float(np.percentile(errors, 90)) if len(errors) > 0 else 2.0, 2.0)

    cell_h = max(1.0, float(height) / float(grid_rows))
    cell_w = max(1.0, float(width) / float(grid_cols))
    cell_counts = np.zeros((grid_rows, grid_cols), dtype=np.int32)
    track_cells: Dict[int, Tuple[int, int]] = {}
    for tid in tids:
        mx, my = _track_mean_xy(tracks[tid])
        gr = min(grid_rows - 1, max(0, int(my / cell_h)))
        gc = min(grid_cols - 1, max(0, int(mx / cell_w)))
        cell_counts[gr, gc] += 1
        track_cells[tid] = (gr, gc)

    scores: Dict[int, float] = {}
    for i, tid in enumerate(tids):
        l_norm = lengths[i] / max_len
        p_norm = parallaxes[i] / max_par
        e_norm = min(1.0, errors[i] / err_scale)
        gr, gc = track_cells[tid]
        d_norm = 1.0 / float(max(1, cell_counts[gr, gc]))
        scores[tid] = float(
            0.30 * l_norm + 0.25 * p_norm + 0.25 * (1.0 - e_norm) + 0.20 * d_norm
        )
    return scores


def _prune_tracks_spatially(
    tracks: Dict[int, Track2D],
    target_count: int,
    width: int,
    height: int,
    grid_rows: int = 5,
    grid_cols: int = 6,
) -> int:
    """空间均匀 + 时序全帧覆盖分层保留高质量点，剔除低质量冗余点，永不删除锁定点与锚点。"""
    active_ids = [tid for tid, tr in tracks.items() if tr.active_length() >= 2]
    if len(active_ids) <= target_count:
        return 0

    protected = {
        tid for tid in active_ids if tracks[tid].is_locked or tracks[tid].is_anchor
    }
    keep: set[int] = set(protected)

    if len(keep) < target_count:
        scores = _score_tracks_for_pruning(tracks, width, height, grid_rows, grid_cols)
        cell_h = max(1.0, float(height) / float(grid_rows))
        cell_w = max(1.0, float(width) / float(grid_cols))

        # 统计每帧已保留的有效轨迹数，防止减点后末段帧或变焦裁剪帧出现轨迹匮乏
        all_frames = sorted({f for tid in active_ids for f in tracks[tid].active_frames()})
        frame_cov: Dict[int, int] = {f: 0 for f in all_frames}
        kept_per_cell = np.zeros((grid_rows, grid_cols), dtype=np.int32)
        track_cell: Dict[int, Tuple[int, int]] = {}
        buckets: Dict[Tuple[int, int], List[int]] = {}

        for tid in active_ids:
            mx, my = _track_mean_xy(tracks[tid])
            gr = min(grid_rows - 1, max(0, int(my / cell_h)))
            gc = min(grid_cols - 1, max(0, int(mx / cell_w)))
            track_cell[tid] = (gr, gc)
            if tid in keep:
                kept_per_cell[gr, gc] += 1
                for f in tracks[tid].active_frames():
                    frame_cov[f] = frame_cov.get(f, 0) + 1
            else:
                buckets.setdefault((gr, gc), []).append(tid)

        for cell in buckets:
            buckets[cell].sort(key=lambda tid: -scores.get(tid, 0.0))

        # 第一步：时序保底——优先为当前观测最少的帧补足高分轨迹，避免任意帧失锁
        min_frame_floor = max(8, min(14, target_count // 2))
        remaining_pool = set(active_ids) - keep
        while len(keep) < target_count and all_frames and remaining_pool:
            weakest_f = min(all_frames, key=lambda f: frame_cov[f])
            if frame_cov[weakest_f] >= min_frame_floor:
                break
            cands = [
                tid for tid in remaining_pool
                if weakest_f in tracks[tid].observations and not tracks[tid].observations[weakest_f].masked_out
            ]
            if not cands:
                # 该帧已无更多可选轨迹，将其移出下限竞争
                all_frames.remove(weakest_f)
                continue
            # 选能同时补足弱帧且所在空间网格点数较少的高分轨迹
            cands.sort(
                key=lambda tid: (int(kept_per_cell[track_cell[tid][0], track_cell[tid][1]]), -scores.get(tid, 0.0))
            )
            chosen = cands[0]
            keep.add(chosen)
            remaining_pool.remove(chosen)
            gr, gc = track_cell[chosen]
            kept_per_cell[gr, gc] += 1
            if chosen in buckets.get((gr, gc), []):
                buckets[(gr, gc)].remove(chosen)
            for f in tracks[chosen].active_frames():
                if f in frame_cov:
                    frame_cov[f] += 1

        # 第二步：空间网格轮转配额择优补齐剩余名额，保证减点后全域均匀覆盖
        while len(keep) < target_count:
            avail = [c for c, lst in buckets.items() if lst]
            if not avail:
                break
            avail.sort(
                key=lambda c: (int(kept_per_cell[c[0], c[1]]), -scores.get(buckets[c][0], 0.0))
            )
            chosen_cell = avail[0]
            tid = buckets[chosen_cell].pop(0)
            if tid in keep:
                continue
            keep.add(tid)
            kept_per_cell[chosen_cell[0], chosen_cell[1]] += 1

    to_delete = [tid for tid in list(tracks.keys()) if tid not in keep]
    for tid in to_delete:
        # 双重保险：绝不删除锁定点与锚点
        if not tracks[tid].is_locked and not tracks[tid].is_anchor:
            del tracks[tid]
    return len(to_delete)


def apply_density_tier(
    frames_gray: Dict[int, np.ndarray],
    tracks: Dict[int, Track2D],
    next_track_id: int,
    target_tier: str,
    width: int,
    height: int,
    mask_result: Optional[DynamicMaskResult] = None,
    anchors: Optional[List[AnchorConstraint]] = None,
    target_low: int = 30,
    target_medium: int = 80,
    target_high: int = 180,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Tuple[int, DensityTierReport, List[str]]:
    """按选定挡位增量增点或质量评分减点，返回 (next_track_id, report, warned_anchor_ids)。"""
    target_count = resolve_target_count(target_tier, target_low, target_medium, target_high)

    # 先同步遮罩排除标记，确保有效点统计准确
    masked_cnt, warned_anchors = apply_mask_to_tracks(tracks, mask_result, anchors)
    before_active = sum(1 for tr in tracks.values() if tr.active_length() >= 2)

    added = 0
    pruned = 0
    if before_active < target_count:
        # 增点模式：严格保留全部已有轨迹与 ID，增量在覆盖不足区补点
        min_dist = max(8.0, min(width, height) / (26.0 if target_tier == "HIGH" else 18.0))
        next_track_id, added = seed_additional_tracks(
            frames_gray=frames_gray,
            tracks=tracks,
            next_track_id=next_track_id,
            target_count=target_count,
            mask_result=mask_result,
            min_distance=min_dist,
            progress_cb=progress_cb,
        )
        masked_cnt, warned_anchors = apply_mask_to_tracks(tracks, mask_result, anchors)
    elif before_active > target_count:
        # 减点模式：综合评分 + 网格均匀配额剔除低质量点，锁定点与锚点永不删除
        pruned = _prune_tracks_spatially(tracks, target_count, width, height)
        if progress_cb:
            progress_cb(1.0)
    else:
        if progress_cb:
            progress_cb(1.0)

    actual = sum(1 for tr in tracks.values() if tr.active_length() >= 2)
    locked_cnt = sum(1 for tr in tracks.values() if tr.is_locked)
    anchor_cnt = sum(1 for tr in tracks.values() if tr.is_anchor)
    insufficient = actual < int(target_count * 0.85)
    warn = ""
    if insufficient:
        warn = (
            f"当前画面非遮罩区可检测稳定特征不足：挡位「{TIER_LABEL_ZH.get(target_tier, target_tier)}」"
            f"目标 {target_count} 点，实际获得 {actual} 点。"
        )
    elif locked_cnt + anchor_cnt > target_count:
        warn = (
            f"锁定点与 3D 锚点总数（{locked_cnt + anchor_cnt}）已超过挡位目标（{target_count}），"
            "已完整保留所有锁定与锚点轨迹。"
        )

    report = DensityTierReport(
        tier=target_tier,
        target_count=target_count,
        actual_count=actual,
        locked_count=locked_cnt,
        anchor_count=anchor_cnt,
        added_count=added,
        pruned_count=pruned,
        masked_excluded_count=masked_cnt,
        insufficient_features=insufficient,
        warning_msg=warn,
    )
    return next_track_id, report, warned_anchors
