# -*- coding: utf-8 -*-
"""动态物体自动遮罩与手动画笔修补模块。

核心设计（「语义类别 + 运动一致性」双重判定）：
1. 默认零外部模型依赖路径：
   - 计算相邻帧稠密光流（cv2 Farneback 加速，或纯 NumPy 多尺度块级 Lucas-Kanade 降级）
     与帧间亮度归一化差分；
   - 在采样光流对应点上用 RANSAC 同时拟合基础矩阵 F（Sampson 极线残差）与
     单应矩阵 H（对称传输残差）：
       * Sampson 残差：
         e_Sampson(x1, x2; F) = (x2^T F x1)^2 / ((F x1)_0^2 + (F x1)_1^2 + (F^T x2)_0^2 + (F^T x2)_1^2)
       * 单应重投影残差：
         e_H(x1, x2; H) = || pi(H x1) - x2 ||_2
     取几何残差更合理的全局相机运动模型（兼容一般 3D 视差场景与平面/纯旋转场景），
     将不满足全局相机运动模型的离群区域判定为运动前景；
   - 通过纯 NumPy 形态学闭运算（膨胀后腐蚀）、最小连通域面积过滤、遮罩膨胀与边缘羽化生成
     与原视频同分辨率、同帧号的二值遮罩（1=排除，0=静态背景）。
2. 可选增强路径（YOLO / ONNX 实例分割）：
   - 检测 person / animal / car / bicycle 等动态类别；
   - 在默认「仅遮罩运动中的动态物体」模式下，仅当该语义实例内部几何运动残差超阈值时才遮罩，
     既不误删静止站立的人，也不漏掉晃动前景。
3. 手动修补层与自动层分离保存，支持增加/擦除画笔、红半透明叠显及 PNG 序列导入导出。
"""

from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from .deps_and_state import DynamicMaskResult, _try_import

DYNAMIC_SEMANTIC_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "bird", "cat", "dog", "horse", "sheep", "cow", "bear",
}


# ---------------------------------------------------------------------------
# 纯 NumPy 形态学、滤波与连通域工具（零 scipy/cv2 依赖）
# ---------------------------------------------------------------------------

def _box_filter_2d(img: np.ndarray, radius: int) -> np.ndarray:
    """使用二维积分图实现的 O(HW) 均值盒式滤波。"""
    if radius <= 0:
        return img.astype(np.float32, copy=True)
    h, w = img.shape
    pad = np.pad(img.astype(np.float32), ((radius, radius), (radius, radius)), mode="edge")
    cs = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    k = 2 * radius + 1
    out = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    return out / float(k * k)


def _morph_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """纯 NumPy 可分离最大值膨胀。"""
    if radius <= 0:
        return (mask > 0).astype(np.uint8)
    m = (mask > 0).astype(np.float32)
    return (_box_filter_2d(m, radius) > 1e-6).astype(np.uint8)


def _morph_erode(mask: np.ndarray, radius: int) -> np.ndarray:
    """纯 NumPy 可分离最小值腐蚀。"""
    if radius <= 0:
        return (mask > 0).astype(np.uint8)
    inv = (mask == 0).astype(np.uint8)
    return (1 - _morph_dilate(inv, radius)).astype(np.uint8)


def _morph_close(mask: np.ndarray, radius: int) -> np.ndarray:
    """形态学闭运算（先膨胀后腐蚀，填补动态物体内部空洞）。"""
    return _morph_erode(_morph_dilate(mask, radius), radius)


def _filter_min_area(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    """过滤小于 min_area_px 的孤立连通噪点区域（在降采样网格上快速 BFS）。"""
    if min_area_px <= 1 or int(mask.sum()) == 0:
        return mask
    h, w = mask.shape
    scale = max(1, int(round(max(h, w) / 240.0)))
    small = mask[::scale, ::scale] > 0
    sh, sw = small.shape
    visited = np.zeros((sh, sw), dtype=np.bool_)
    keep_small = np.zeros((sh, sw), dtype=np.uint8)
    min_small = max(1, int(round(min_area_px / float(scale * scale))))

    ys, xs = np.where(small)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        comp: List[Tuple[int, int]] = []
        while stack:
            cy, cx = stack.pop()
            comp.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < sh and 0 <= nx < sw and small[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if len(comp) >= min_small:
            for cy, cx in comp:
                keep_small[cy, cx] = 1

    if scale == 1:
        return keep_small
    keep_up = np.repeat(np.repeat(keep_small, scale, axis=0), scale, axis=1)[:h, :w]
    return np.bitwise_and(mask, keep_up).astype(np.uint8)


def _resize_nn(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """纯 NumPy 最近邻缩放。"""
    in_h, in_w = arr.shape[:2]
    if in_h == out_h and in_w == out_w:
        return arr.copy()
    yi = np.clip((np.arange(out_h) * in_h) // out_h, 0, in_h - 1)
    xi = np.clip((np.arange(out_w) * in_w) // out_w, 0, in_w - 1)
    return np.ascontiguousarray(arr[np.ix_(yi, xi)])


# ---------------------------------------------------------------------------
# 光流与全局几何 RANSAC 残差（纯 NumPy + 可选 OpenCV 加速）
# ---------------------------------------------------------------------------

def _compute_dense_flow(
    gray1: np.ndarray, gray2: np.ndarray, work_w: int = 240
) -> Tuple[np.ndarray, np.ndarray, float]:
    """计算低分辨率稠密光流 (u, v) 与缩放因子 scale = orig_w / work_w。"""
    h, w = gray1.shape
    scale = max(1.0, float(w) / float(work_w))
    sw = max(32, int(round(w / scale)))
    sh = max(24, int(round(h / scale)))

    cv2 = _try_import("cv2")
    if cv2 is not None:
        g1 = cv2.resize(gray1, (sw, sh), interpolation=cv2.INTER_AREA)
        g2 = cv2.resize(gray2, (sw, sh), interpolation=cv2.INTER_AREA)
        flow = cv2.calcOpticalFlowFarneback(
            g1, g2, None, 0.5, 3, 13, 3, 5, 1.1, 0
        )
        return (
            np.ascontiguousarray(flow[:, :, 0], dtype=np.float64),
            np.ascontiguousarray(flow[:, :, 1], dtype=np.float64),
            scale,
        )

    # 纯 NumPy 3 层金字塔向量化 Lucas-Kanade 稠密光流
    g1 = _resize_nn(gray1, sh, sw).astype(np.float32) / 255.0
    g2 = _resize_nn(gray2, sh, sw).astype(np.float32) / 255.0

    # 构造 3 层图像金字塔
    pyr1 = [g1]
    pyr2 = [g2]
    for _ in range(2):
        p1 = pyr1[-1]
        p2 = pyr2[-1]
        nh, nw = max(16, p1.shape[0] // 2), max(16, p1.shape[1] // 2)
        pyr1.append(_resize_nn(_box_filter_2d(p1, 1), nh, nw))
        pyr2.append(_resize_nn(_box_filter_2d(p2, 1), nh, nw))

    u = np.zeros_like(pyr1[-1], dtype=np.float32)
    v = np.zeros_like(pyr1[-1], dtype=np.float32)
    win_r = 4

    for lvl in range(len(pyr1) - 1, -1, -1):
        i1 = _box_filter_2d(pyr1[lvl], 1)
        i2 = _box_filter_2d(pyr2[lvl], 1)
        lh, lw = i1.shape
        if u.shape != (lh, lw):
            u = _resize_nn(u, lh, lw) * (float(lw) / float(u.shape[1]))
            v = _resize_nn(v, lh, lw) * (float(lh) / float(v.shape[0]))

        yy, xx = np.mgrid[0:lh, 0:lw].astype(np.float32)
        ix = np.zeros_like(i1)
        iy = np.zeros_like(i1)
        ix[:, 1:-1] = 0.5 * (i1[:, 2:] - i1[:, :-2])
        iy[1:-1, :] = 0.5 * (i1[2:, :] - i1[:-2, :])

        sxx = _box_filter_2d(ix * ix, win_r) + 1e-4
        syy = _box_filter_2d(iy * iy, win_r) + 1e-4
        sxy = _box_filter_2d(ix * iy, win_r)
        det = sxx * syy - sxy * sxy + 1e-6

        for _ in range(3):
            wx = np.clip(xx + u, 0.0, lw - 1.001)
            wy = np.clip(yy + v, 0.0, lh - 1.001)
            x0 = wx.astype(np.int32)
            y0 = wy.astype(np.int32)
            fx = wx - x0
            fy = wy - y0
            w2 = (
                i2[y0, x0] * (1.0 - fx) * (1.0 - fy)
                + i2[y0, x0 + 1] * fx * (1.0 - fy)
                + i2[y0 + 1, x0] * (1.0 - fx) * fy
                + i2[y0 + 1, x0 + 1] * fx * fy
            )
            it = w2 - i1
            b1 = -_box_filter_2d(ix * it, win_r)
            b2 = -_box_filter_2d(iy * it, win_r)
            du = np.clip((syy * b1 - sxy * b2) / det, -3.0, 3.0)
            dv = np.clip((-sxy * b1 + sxx * b2) / det, -3.0, 3.0)
            u += du
            v += dv

    return u.astype(np.float64), v.astype(np.float64), scale


def _normalize_points_2d(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hartley 各向同性归一化，提高 8 点法与 DLT 数值稳定性。"""
    mean = pts.mean(axis=0)
    shifted = pts - mean
    dist = np.sqrt(np.sum(shifted ** 2, axis=1)).mean()
    s = np.sqrt(2.0) / max(float(dist), 1e-8)
    T = np.array(
        [[s, 0.0, -s * mean[0]], [0.0, s, -s * mean[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    pts_h = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    pts_n = (T @ pts_h.T).T
    return pts_n[:, :2], T


def estimate_homography_dlt(p1: np.ndarray, p2: np.ndarray) -> Optional[np.ndarray]:
    """归一化 DLT 求解单应矩阵 H（满足 x2 ~ H x1）。"""
    if len(p1) < 4:
        return None
    q1, T1 = _normalize_points_2d(p1)
    q2, T2 = _normalize_points_2d(p2)
    n = len(q1)
    A = np.zeros((2 * n, 9), dtype=np.float64)
    x1, y1 = q1[:, 0], q1[:, 1]
    x2, y2 = q2[:, 0], q2[:, 1]
    A[0::2, 0] = -x1
    A[0::2, 1] = -y1
    A[0::2, 2] = -1.0
    A[0::2, 6] = x2 * x1
    A[0::2, 7] = x2 * y1
    A[0::2, 8] = x2
    A[1::2, 3] = -x1
    A[1::2, 4] = -y1
    A[1::2, 5] = -1.0
    A[1::2, 6] = y2 * x1
    A[1::2, 7] = y2 * y1
    A[1::2, 8] = y2
    try:
        _, _, vt = np.linalg.svd(A)
        Hn = vt[-1].reshape(3, 3)
        H = np.linalg.inv(T2) @ Hn @ T1
        if abs(H[2, 2]) > 1e-10:
            H /= H[2, 2]
        return H
    except np.linalg.LinAlgError:
        return None


def estimate_fundamental_8pt(p1: np.ndarray, p2: np.ndarray) -> Optional[np.ndarray]:
    """归一化 8 点法求解基础矩阵 F（满足 x2^T F x1 = 0 且 rank(F)=2）。"""
    if len(p1) < 8:
        return None
    q1, T1 = _normalize_points_2d(p1)
    q2, T2 = _normalize_points_2d(p2)
    x1, y1 = q1[:, 0], q1[:, 1]
    x2, y2 = q2[:, 0], q2[:, 1]
    A = np.column_stack([
        x2 * x1, x2 * y1, x2,
        y2 * x1, y2 * y1, y2,
        x1, y1, np.ones(len(q1), dtype=np.float64),
    ])
    try:
        _, _, vt = np.linalg.svd(A)
        Fn = vt[-1].reshape(3, 3)
        U, S, Vt = np.linalg.svd(Fn)
        S[2] = 0.0
        Fn = U @ np.diag(S) @ Vt
        F = T2.T @ Fn @ T1
        norm = np.linalg.norm(F)
        if norm < 1e-12:
            return None
        return F / norm
    except np.linalg.LinAlgError:
        return None


def sampson_error_px(p1: np.ndarray, p2: np.ndarray, F: np.ndarray) -> np.ndarray:
    """计算 Sampson 一阶几何极线残差（像素单位）：sqrt(e_Sampson)。"""
    n = len(p1)
    x1 = np.concatenate([p1, np.ones((n, 1), dtype=np.float64)], axis=1)
    x2 = np.concatenate([p2, np.ones((n, 1), dtype=np.float64)], axis=1)
    Fx1 = (F @ x1.T).T
    FTx2 = (F.T @ x2.T).T
    num = np.sum(x2 * Fx1, axis=1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + FTx2[:, 0] ** 2 + FTx2[:, 1] ** 2 + 1e-12
    return np.sqrt(num / den)


def homography_error_px(p1: np.ndarray, p2: np.ndarray, H: np.ndarray) -> np.ndarray:
    """计算单应前向重投影残差 || pi(H x1) - x2 ||_2（像素单位）。"""
    n = len(p1)
    x1 = np.concatenate([p1, np.ones((n, 1), dtype=np.float64)], axis=1)
    proj = (H @ x1.T).T
    z = np.where(np.abs(proj[:, 2:3]) < 1e-8, 1e-8, proj[:, 2:3])
    xy = proj[:, :2] / z
    return np.linalg.norm(xy - p2, axis=1)


def fit_global_motion_residuals(
    u: np.ndarray, v: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, float]:
    """在稠密光流场上执行 RANSAC 全局相机运动模型（H 与 F 双模型优选），
    返回全图每个像素的运动不一致残差图（单位：降采样像素）。
    """
    sh, sw = u.shape
    step = max(2, min(sh, sw) // 28)
    ys, xs = np.mgrid[2:sh - 2:step, 2:sw - 2:step]
    p1 = np.column_stack([xs.ravel().astype(np.float64), ys.ravel().astype(np.float64)])
    p2 = p1 + np.column_stack([u[ys, xs].ravel(), v[ys, xs].ravel()])

    # 过滤掉极值野点光流样本
    mag = np.linalg.norm(p2 - p1, axis=1)
    valid = np.isfinite(mag) & (mag < max(sh, sw) * 0.25)
    p1_v = p1[valid]
    p2_v = p2[valid]
    if len(p1_v) < 12:
        return np.zeros((sh, sw), dtype=np.float64), 0.0

    # 1) RANSAC 拟合单应矩阵 H（擅长捕捉纯旋转、缩放、远程背景及主平面）
    best_H = None
    best_h_inl = -1
    h_thresh = 1.2
    for _ in range(90):
        idx = rng.choice(len(p1_v), size=4, replace=False)
        H = estimate_homography_dlt(p1_v[idx], p2_v[idx])
        if H is None:
            continue
        err = homography_error_px(p1_v, p2_v, H)
        cnt = int(np.sum(err < h_thresh))
        if cnt > best_h_inl:
            best_h_inl = cnt
            best_H = H
    if best_H is not None:
        inl = homography_error_px(p1_v, p2_v, best_H) < h_thresh * 1.5
        if int(np.sum(inl)) >= 6:
            H_ref = estimate_homography_dlt(p1_v[inl], p2_v[inl])
            if H_ref is not None:
                best_H = H_ref

    # 2) RANSAC 拟合基础矩阵 F（擅长捕捉带显著 3D 视差的静态场景，避免把近景静物误判为动态！）
    best_F = None
    best_f_inl = -1
    f_thresh = 1.0
    if len(p1_v) >= 16:
        for _ in range(90):
            idx = rng.choice(len(p1_v), size=8, replace=False)
            F = estimate_fundamental_8pt(p1_v[idx], p2_v[idx])
            if F is None:
                continue
            err = sampson_error_px(p1_v, p2_v, F)
            cnt = int(np.sum(err < f_thresh))
            if cnt > best_f_inl:
                best_f_inl = cnt
                best_F = F
        if best_F is not None:
            inl = sampson_error_px(p1_v, p2_v, best_F) < f_thresh * 1.5
            if int(np.sum(inl)) >= 10:
                F_ref = estimate_fundamental_8pt(p1_v[inl], p2_v[inl])
                if F_ref is not None:
                    best_F = F_ref

    # 全图计算 H 与 F 残差
    yy, xx = np.mgrid[0:sh, 0:sw]
    all_p1 = np.column_stack([xx.ravel().astype(np.float64), yy.ravel().astype(np.float64)])
    all_p2 = all_p1 + np.column_stack([u.ravel(), v.ravel()])

    err_h = (
        homography_error_px(all_p1, all_p2, best_H).reshape((sh, sw))
        if best_H is not None
        else np.full((sh, sw), 99.0, dtype=np.float64)
    )
    err_f = (
        sampson_error_px(all_p1, all_p2, best_F).reshape((sh, sw))
        if best_F is not None
        else err_h.copy()
    )

    # 双重几何保护机制：
    # - 若存在显著 3D 视差，静态近景柱子在 H 下有视差残差，但在 F 下 Sampson 极线残差≈0！
    # - 若是纯旋转/纯变焦，F 退化但 H 精确贴合静态背景。
    # 因此静态背景至少满足 H 或 F 之一；只有同时违反全局静态几何（或当 F 有效时显著违反极线约束
    # 且偏离主背景速度场）的区域才被判定为运动物体！
    h_med = float(np.median(err_h))
    f_med = float(np.median(err_f))
    if best_F is not None and f_med < 0.7 * max(h_med, 0.2) and best_f_inl >= int(0.45 * len(p1_v)):
        # 存在明显 3D 视差：以极线 Sampson 残差为主，辅以局部光流方向一致性
        residual = np.minimum(err_f, err_h)
        # 对沿极线运动但速度显著异常的前景，叠加与 H 残差的软下界保护
        bg_p90_h = float(np.percentile(err_h, 80))
        residual = np.maximum(residual, np.maximum(0.0, err_h - max(bg_p90_h * 1.8, 2.5)) * 0.65)
    else:
        residual = err_h

    return residual, float(np.median(residual))


# ---------------------------------------------------------------------------
# 可选语义实例分割增强（YOLO / ONNX，缺失时静默降级并提示）
# ---------------------------------------------------------------------------

def _detect_semantic_dynamic_boxes(
    rgb: np.ndarray, model_path: str
) -> Tuple[Optional[List[Tuple[int, int, int, int, Optional[np.ndarray]]]], str]:
    """尝试使用 ultralytics YOLO 模型检测动态语义类别区域。"""
    ultralytics = _try_import("ultralytics")
    if ultralytics is None:
        return None, "未安装 ultralytics，自动降级为纯几何光流 RANSAC 动态遮罩"
    if not model_path or not os.path.isfile(model_path):
        return None, "未配置有效的分割模型路径，自动降级为纯几何光流 RANSAC 动态遮罩"
    try:
        model = ultralytics.YOLO(model_path)
        res_list = model.predict(rgb, verbose=False)
        regions: List[Tuple[int, int, int, int, Optional[np.ndarray]]] = []
        h, w = rgb.shape[:2]
        for res in res_list:
            names = getattr(res, "names", {})
            boxes = getattr(res, "boxes", None)
            masks = getattr(res, "masks", None)
            if boxes is None:
                continue
            cls_ids = boxes.cls.cpu().numpy().astype(int).tolist()
            xyxy = boxes.xyxy.cpu().numpy()
            mask_data = masks.data.cpu().numpy() if masks is not None else None
            for i, cid in enumerate(cls_ids):
                cname = str(names.get(cid, "")).lower()
                if cname not in DYNAMIC_SEMANTIC_CLASSES:
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in xyxy[i]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                seg_m = None
                if mask_data is not None and i < len(mask_data):
                    seg_m = (_resize_nn(mask_data[i], h, w) > 0.5).astype(np.uint8)
                regions.append((x1, y1, x2, y2, seg_m))
        return regions, "yolo_motion"
    except Exception as exc:
        return None, f"语义模型推理失败（{exc}），已降级为光流 RANSAC 动态遮罩"


# ---------------------------------------------------------------------------
# 主入口：逐帧生成动态遮罩
# ---------------------------------------------------------------------------

def compute_dynamic_masks(
    frames_gray: Dict[int, np.ndarray],
    frames_rgb: Dict[int, np.ndarray],
    mode: str = "MOVING_DYNAMIC",
    sensitivity: float = 0.5,
    dilate_px: int = 8,
    min_area_px: int = 400,
    semantic_model_path: str = "",
    existing_result: Optional[DynamicMaskResult] = None,
    preserve_manual: bool = True,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> DynamicMaskResult:
    """为所有采样帧计算与原视频同分辨率、同帧号的动态物体二值遮罩。"""
    sorted_frames = sorted(frames_gray.keys())
    if not sorted_frames:
        raise ValueError("尚未加载视频帧，无法生成动态遮罩。")
    h, w = frames_gray[sorted_frames[0]].shape

    result = DynamicMaskResult(
        width=w,
        height=h,
        mode=mode,
        backend_used="disabled" if mode == "OFF" else "optical_flow_ransac",
    )
    if preserve_manual and existing_result is not None and existing_result.width == w and existing_result.height == h:
        result.manual_add = {k: v.copy() for k, v in existing_result.manual_add.items()}
        result.manual_erase = {k: v.copy() for k, v in existing_result.manual_erase.items()}

    if mode == "OFF":
        for f in sorted_frames:
            result.auto_masks[f] = np.zeros((h, w), dtype=np.uint8)
            result.feather_maps[f] = np.zeros((h, w), dtype=np.float32)
        result.coverage_ratio = _compute_mean_coverage(result, sorted_frames)
        return result

    # 灵敏度 sensitivity ∈ [0.05, 1.0] -> 残差阈值（灵敏度越高阈值越低）
    sens = float(np.clip(sensitivity, 0.05, 1.0))
    base_thresh = 0.55 + (1.0 - sens) * 2.4
    rng = np.random.default_rng(20260503)

    use_semantic = bool(semantic_model_path and os.path.isfile(semantic_model_path))
    semantic_warn = ""
    raw_masks_small: Dict[int, np.ndarray] = {}

    for idx, f in enumerate(sorted_frames):
        # 选取相邻参考帧（优先与下一帧，末帧与前一帧）
        if idx < len(sorted_frames) - 1:
            f_nb = sorted_frames[idx + 1]
        else:
            f_nb = sorted_frames[idx - 1]

        g1 = frames_gray[f]
        g2 = frames_gray[f_nb]
        u, v, scale = _compute_dense_flow(g1, g2, work_w=240)
        res_map, bg_med = fit_global_motion_residuals(u, v, rng)

        # 结合归一化帧间差分，过滤低纹理区的噪声光流
        sh, sw = res_map.shape
        s1 = _resize_nn(g1, sh, sw).astype(np.float32)
        s2 = _resize_nn(g2, sh, sw).astype(np.float32)
        # 亮度均值对齐，抑制曝光波动导致的误判
        s2_norm = s2 * (float(s1.mean() + 1.0) / float(s2.mean() + 1.0))
        diff = _box_filter_2d(np.abs(s1 - s2_norm), 2)

        # 局部残差平滑与自适应阈值
        res_smooth = _box_filter_2d(res_map, 2)
        mad = float(np.median(np.abs(res_smooth - bg_med))) + 1e-4
        thresh = max(base_thresh, bg_med + (3.2 - 1.5 * sens) * 1.4826 * mad)

        motion_small = ((res_smooth > thresh) & (diff > 5.0)).astype(np.uint8)
        # 形态学闭运算填充运动目标内部轮廓空洞
        close_r = max(2, int(round(6.0 / max(scale, 1.0))))
        motion_small = _morph_close(motion_small, close_r)
        raw_masks_small[f] = motion_small

        # 放大回视频原始分辨率
        mask_full = _resize_nn(motion_small, h, w).astype(np.uint8)

        # 可选语义增强路径（「语义类别 + 运动一致性」双重判定）
        if use_semantic and f in frames_rgb:
            regions, tag = _detect_semantic_dynamic_boxes(frames_rgb[f], semantic_model_path)
            if regions is None:
                semantic_warn = tag
                use_semantic = False
            else:
                result.backend_used = tag
                sem_mask = np.zeros((h, w), dtype=np.uint8)
                res_full = _resize_nn(res_smooth, h, w)
                for x1, y1, x2, y2, seg_m in regions:
                    inst_m = seg_m if seg_m is not None else np.zeros((h, w), dtype=np.uint8)
                    if seg_m is None:
                        inst_m[y1:y2, x1:x2] = 1
                    if mode == "ALL_DYNAMIC_CLASS":
                        sem_mask = np.bitwise_or(sem_mask, inst_m)
                    else:
                        # 仅遮罩运动中的动态物体：检查实例内部 75% 分位运动残差
                        vals = res_full[inst_m > 0]
                        if vals.size > 0 and float(np.percentile(vals, 75)) > thresh * 0.8:
                            sem_mask = np.bitwise_or(sem_mask, inst_m)
                # 融合语义动态区域与未命名运动前景（如晃动树枝/外来物体）
                mask_full = np.bitwise_or(sem_mask, mask_full)
        elif mode == "ALL_DYNAMIC_CLASS" and not use_semantic:
            if not semantic_warn:
                semantic_warn = (
                    "「遮罩全部动态类别」未配置语义分割模型，已降级为高灵敏度运动遮罩"
                )
            hi_small = _morph_close((res_smooth > thresh * 0.75).astype(np.uint8), close_r)
            mask_full = _resize_nn(hi_small, h, w).astype(np.uint8)

        # 最小面积过滤 + 膨胀安全边距 + 边缘羽化
        mask_full = _filter_min_area(mask_full, int(min_area_px))
        if dilate_px > 0:
            # 在降采样比例上做一次快膨胀以保证大分辨率速度
            eff_r = max(1, int(round(dilate_px / max(scale, 1.0))))
            m_dn = _resize_nn(mask_full, sh, sw)
            m_dn = _morph_dilate(m_dn, eff_r)
            mask_full = _resize_nn(m_dn, h, w).astype(np.uint8)

        feather = _box_filter_2d(mask_full.astype(np.float32), max(2, dilate_px // 2))
        result.auto_masks[f] = mask_full
        result.feather_maps[f] = np.clip(feather, 0.0, 1.0).astype(np.float32)

        if progress_cb:
            progress_cb((idx + 1) / max(len(sorted_frames), 1))

    result.warning_msg = semantic_warn
    result.coverage_ratio = _compute_mean_coverage(result, sorted_frames)
    return result


def _compute_mean_coverage(mask_res: DynamicMaskResult, frames: List[int]) -> float:
    if not frames:
        return 0.0
    ratios = [float(mask_res.effective_mask(f).mean()) for f in frames]
    return float(np.mean(ratios))


# ---------------------------------------------------------------------------
# 手动画笔修补与 PNG 序列导入/导出
# ---------------------------------------------------------------------------

def paint_manual_mask_brush(
    mask_res: DynamicMaskResult,
    frame: int,
    cx_px: float,
    cy_px: float,
    radius_px: int,
    paint_mode: str = "ADD",
) -> None:
    """在指定帧上执行圆形画笔修补（ADD=增加遮罩 / ERASE=擦除遮罩）。"""
    h, w = mask_res.height, mask_res.width
    r = max(1, int(radius_px))
    y0, y1 = max(0, int(cy_px) - r), min(h, int(cy_px) + r + 1)
    x0, x1 = max(0, int(cx_px) - r), min(w, int(cx_px) + r + 1)
    if y1 <= y0 or x1 <= x0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    circle = ((xx - cx_px) ** 2 + (yy - cy_px) ** 2) <= float(r * r)

    if frame not in mask_res.manual_add:
        mask_res.manual_add[frame] = np.zeros((h, w), dtype=np.uint8)
    if frame not in mask_res.manual_erase:
        mask_res.manual_erase[frame] = np.zeros((h, w), dtype=np.uint8)

    if paint_mode == "ADD":
        mask_res.manual_add[frame][y0:y1, x0:x1][circle] = 1
        mask_res.manual_erase[frame][y0:y1, x0:x1][circle] = 0
    else:
        mask_res.manual_erase[frame][y0:y1, x0:x1][circle] = 1
        mask_res.manual_add[frame][y0:y1, x0:x1][circle] = 0

    mask_res.coverage_ratio = _compute_mean_coverage(
        mask_res, sorted(mask_res.auto_masks.keys())
    )


def clear_manual_mask_edits(mask_res: DynamicMaskResult) -> None:
    """清除全部手动修补层，恢复纯自动遮罩。"""
    mask_res.manual_add.clear()
    mask_res.manual_erase.clear()
    mask_res.coverage_ratio = _compute_mean_coverage(
        mask_res, sorted(mask_res.auto_masks.keys())
    )


def build_red_overlay_rgba(
    rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45
) -> np.ndarray:
    """生成半透明红色遮罩叠加图（float32 RGBA，供 Blender Image 预览显示）。"""
    out = rgb.astype(np.float32) / 255.0
    m = (mask > 0).astype(np.float32)[:, :, None]
    red = np.array([1.0, 0.12, 0.12], dtype=np.float32)[None, None, :]
    blended = out * (1.0 - m * alpha) + red * (m * alpha)
    rgba = np.concatenate(
        [blended, np.ones((rgb.shape[0], rgb.shape[1], 1), dtype=np.float32)], axis=2
    )
    return np.ascontiguousarray(rgba, dtype=np.float32)


def export_mask_sequence(mask_res: DynamicMaskResult, out_dir: str) -> int:
    """使用 Blender 原生 Image API 导出遮罩 PNG 序列（零 PIL/cv2 依赖）。"""
    import bpy

    os.makedirs(out_dir, exist_ok=True)
    count = 0
    h, w = mask_res.height, mask_res.width
    for f in sorted(mask_res.auto_masks.keys()):
        eff = mask_res.effective_mask(f)
        # 转为左下角原点的 RGBA float32
        val = eff[::-1, :].astype(np.float32)
        rgba = np.stack([val, val, val, np.ones_like(val)], axis=2).ravel()
        img = bpy.data.images.new(f"__cmr_exp_{f}", width=w, height=h, alpha=False)
        try:
            img.pixels.foreach_set(rgba)
            img.filepath_raw = os.path.join(out_dir, f"mask_{f:05d}.png")
            img.file_format = "PNG"
            img.save()
            count += 1
        finally:
            bpy.data.images.remove(img)
    return count


def import_mask_sequence(
    in_dir: str,
    target_frames: List[int],
    width: int,
    height: int,
    existing_result: Optional[DynamicMaskResult] = None,
) -> DynamicMaskResult:
    """从图片目录导入外部遮罩 PNG 序列（支持 mask_00001.png 或按序匹配）。"""
    import bpy

    if not os.path.isdir(in_dir):
        raise FileNotFoundError(f"遮罩目录不存在：{in_dir}")

    files = sorted(
        fn for fn in os.listdir(in_dir)
        if fn.lower().endswith((".png", ".bmp", ".jpg", ".jpeg", ".tif"))
    )
    if not files:
        raise ValueError("目录中未找到遮罩图片文件。")

    res = DynamicMaskResult(
        width=width, height=height, mode="IMPORTED", backend_used="image_sequence"
    )
    if existing_result is not None and existing_result.width == width and existing_result.height == height:
        res.manual_add = {k: v.copy() for k, v in existing_result.manual_add.items()}
        res.manual_erase = {k: v.copy() for k, v in existing_result.manual_erase.items()}

    file_by_frame: Dict[int, str] = {}
    for fn in files:
        digits = "".join(ch for ch in os.path.splitext(fn)[0] if ch.isdigit())
        if digits:
            file_by_frame[int(digits)] = os.path.join(in_dir, fn)

    for idx, f in enumerate(target_frames):
        fpath = file_by_frame.get(f)
        if fpath is None and idx < len(files):
            fpath = os.path.join(in_dir, files[idx])
        if fpath is None:
            res.auto_masks[f] = np.zeros((height, width), dtype=np.uint8)
            continue
        im = bpy.data.images.load(fpath, check_existing=False)
        try:
            iw, ih = int(im.size[0]), int(im.size[1])
            ch = int(im.channels)
            buf = np.empty(iw * ih * ch, dtype=np.float32)
            im.pixels.foreach_get(buf)
            gray = buf.reshape((ih, iw, ch))[::-1, :, 0]
            bin_m = (gray > 0.5).astype(np.uint8)
            res.auto_masks[f] = _resize_nn(bin_m, height, width).astype(np.uint8)
        finally:
            bpy.data.images.remove(im)

    res.coverage_ratio = _compute_mean_coverage(res, target_frames)
    return res
