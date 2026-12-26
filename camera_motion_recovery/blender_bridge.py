# -*- coding: utf-8 -*-
"""Blender 5.3 安全场景桥接、预览隔离、原生 MovieClip 同步与导出模块。

Blender 5.3 专属兼容保障：
1. mathutils -> NumPy 转换统一经由 to_f64_contiguous（规避 5.0+ float32 非连续视图）；
2. 动画 F-Curve 兼容 Blender 5.x Slotted Actions（action.layers[0].strips[0].channelbag(slot).fcurves），
   并保留向旧 action.fcurves 的自动探测回退；
3. 不依赖 bpy.data.all_ids 顺序，不使用 scene["xxx"] 字典访问 RNA 属性，不依赖 gpu 模块；
4. 严格结果隔离：求解结果默认写入独立集合 CMR_Generated 下的预览相机 "RecoveredCamera_Preview"，
   绝不修改用户既有场景物体、灯光、网格或变换；仅在用户确认「应用结果」后才写入 "RecoveredCamera"。
"""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional, Tuple
import numpy as np

from .deps_and_state import (
    AnchorConstraint,
    DynamicMaskResult,
    SolveResult,
    Track2D,
    VideoMeta,
    to_f64_contiguous,
)
from .dynamic_mask import build_red_overlay_rgba
from .smoothing import sparsify_keyframe_indices

COLLECTION_NAME = "CMR_Generated"
PREVIEW_CAMERA_NAME = "RecoveredCamera_Preview"
TARGET_CAMERA_NAME = "RecoveredCamera"
SPARSE_CLOUD_NAME = "CMR_SparseCloud"
TRAJECTORY_CURVE_NAME = "CMR_CameraPath"
MASK_OVERLAY_IMAGE_NAME = "CMR_MaskOverlay"


def _ensure_generated_collection(scene):
    """获取或创建插件专属集合 CMR_Generated，与用户既有场景物体完全隔离。"""
    import bpy

    col = bpy.data.collections.get(COLLECTION_NAME)
    if col is None:
        col = bpy.data.collections.new(COLLECTION_NAME)
    if col.name not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def _get_or_create_camera(scene, cam_name: str):
    """在 CMR_Generated 集合中获取或创建指定名称的相机对象。"""
    import bpy

    col = _ensure_generated_collection(scene)
    obj = bpy.data.objects.get(cam_name)
    if obj is not None and obj.type == "CAMERA":
        if obj.name not in col.objects:
            col.objects.link(obj)
        return obj

    cam_data = bpy.data.cameras.new(cam_name)
    obj = bpy.data.objects.new(cam_name, cam_data)
    col.objects.link(obj)
    return obj


def _iter_id_fcurves(id_data) -> list:
    """兼容 Blender 5.3 Slotted Action 与旧版 Action 的 F-Curve 读取封装。"""
    ad = getattr(id_data, "animation_data", None)
    if ad is None or ad.action is None:
        return []
    act = ad.action
    if hasattr(act, "fcurves"):
        return list(act.fcurves)
    if hasattr(act, "layers") and len(act.layers) > 0:
        slot = getattr(ad, "action_slot", None)
        for layer in act.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbag") and slot is not None:
                    cb = strip.channelbag(slot)
                    if cb is not None and hasattr(cb, "fcurves"):
                        return list(cb.fcurves)
    return []


def _set_fcurve_interpolation(id_data, interp: str = "LINEAR") -> None:
    """将对象/相机数据块上所有关键帧插值统一设为指定模式（LINEAR/BEZIER）。"""
    for fc in _iter_id_fcurves(id_data):
        for kp in fc.keyframe_points:
            kp.interpolation = interp


def _get_or_load_movieclip(filepath: str):
    """以严格只读方式复用或加载 Blender MovieClip，绝不改动原视频。"""
    import bpy

    abs_p = os.path.abspath(filepath)
    for clip in bpy.data.movieclips:
        try:
            if os.path.abspath(bpy.path.abspath(clip.filepath)) == abs_p:
                return clip
        except Exception:
            continue
    return bpy.data.movieclips.load(abs_p, check_existing=True)


def attach_camera_video_background(cam_obj, meta: VideoMeta, overlay_image=None, show_overlay: bool = False) -> None:
    """在相机背景图中叠加原视频或半透明红色遮罩预览图，帧号严格一一对应。"""
    cam_data = cam_obj.data
    if not hasattr(cam_data, "background_images"):
        return
    cam_data.show_background_images = True
    cam_data.background_images.clear()

    if show_overlay and overlay_image is not None:
        bg = cam_data.background_images.new()
        bg.source = "IMAGE"
        bg.image = overlay_image
        bg.alpha = 0.85
        bg.display_depth = "FRONT"
        bg.frame_method = "FIT"
        return

    if meta and os.path.isfile(meta.filepath):
        clip = _get_or_load_movieclip(meta.filepath)
        bg = cam_data.background_images.new()
        bg.source = "MOVIE_CLIP"
        bg.clip = clip
        bg.alpha = 0.65
        bg.display_depth = "BACK"
        bg.frame_method = "FIT"


def update_mask_overlay_image(
    frames_rgb: Dict[int, np.ndarray],
    mask_res: Optional[DynamicMaskResult],
    frame: int,
    alpha: float = 0.45,
):
    """更新或创建用于半透明红色遮罩叠显的 Blender Image 数据块 CMR_MaskOverlay。"""
    import bpy

    if not frames_rgb:
        return None
    if frame not in frames_rgb:
        frame = min(frames_rgb.keys(), key=lambda f: abs(f - frame))
    rgb = frames_rgb[frame]
    h, w = rgb.shape[:2]
    eff = mask_res.effective_mask(frame) if mask_res is not None else np.zeros((h, w), dtype=np.uint8)
    rgba_topdown = build_red_overlay_rgba(rgb, eff, alpha=alpha)
    # 垂直翻转回 Blender 图像左下角坐标系
    rgba_bl = np.ascontiguousarray(rgba_topdown[::-1, :, :], dtype=np.float32)

    img = bpy.data.images.get(MASK_OVERLAY_IMAGE_NAME)
    if img is None or int(img.size[0]) != w or int(img.size[1]) != h:
        if img is not None:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(MASK_OVERLAY_IMAGE_NAME, width=w, height=h, alpha=True)
    img.pixels.foreach_set(rgba_bl.ravel())
    img.update()
    return img


def write_solve_to_camera(
    scene,
    solve_res: SolveResult,
    meta: VideoMeta,
    cam_name: str = PREVIEW_CAMERA_NAME,
    sparsify: bool = False,
    sparse_pos_mm: float = 1.0,
    sparse_rot_deg: float = 0.1,
    sparse_focal_mm: float = 0.15,
    make_active: bool = False,
    show_mask_overlay: bool = False,
    overlay_image=None,
) -> Tuple[object, int]:
    """将 SolveResult 写入指定相机对象的逐帧/抽稀关键帧，返回 (cam_obj, keyframe_count)。"""
    import mathutils

    cam_obj = _get_or_create_camera(scene, cam_name)
    cam_data = cam_obj.data
    fe = solve_res.focal_estimate

    # 配置相机传感器与主点偏移（采用 HORIZONTAL 匹配 f_px = f_mm / sensor_width * W）
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = float(fe.sensor_width_mm)
    cx, cy = fe.principal_point_px
    max_dim = float(max(fe.image_width_px, fe.image_height_px, 1))
    cam_data.shift_x = float(-(cx - fe.image_width_px * 0.5) / max_dim)
    cam_data.shift_y = float((cy - fe.image_height_px * 0.5) / max_dim)

    cam_obj.animation_data_clear()
    cam_data.animation_data_clear()
    cam_obj.rotation_mode = "XYZ"

    all_frames = sorted(solve_res.poses.keys())
    if sparsify and len(all_frames) > 2:
        write_frames = sparsify_keyframe_indices(
            solve_res.poses,
            pos_thresh_mm=sparse_pos_mm,
            rot_thresh_deg=sparse_rot_deg,
            focal_thresh_mm=sparse_focal_mm,
        )
    else:
        write_frames = all_frames

    prev_euler = None
    for f in write_frames:
        pose = solve_res.poses[f]
        loc = to_f64_contiguous(pose.location)
        R = to_f64_contiguous(pose.rotation_mat)
        mat3 = mathutils.Matrix((
            (float(R[0, 0]), float(R[0, 1]), float(R[0, 2])),
            (float(R[1, 0]), float(R[1, 1]), float(R[1, 2])),
            (float(R[2, 0]), float(R[2, 1]), float(R[2, 2])),
        ))
        euler = mat3.to_euler("XYZ", prev_euler) if prev_euler is not None else mat3.to_euler("XYZ")
        prev_euler = euler

        cam_obj.location = (float(loc[0]), float(loc[1]), float(loc[2]))
        cam_obj.rotation_euler = euler
        cam_obj.keyframe_insert(data_path="location", frame=int(f))
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=int(f))

        cam_data.lens = float(pose.focal_mm)
        cam_data.keyframe_insert(data_path="lens", frame=int(f))

    interp = "BEZIER" if sparsify else "LINEAR"
    _set_fcurve_interpolation(cam_obj, interp)
    _set_fcurve_interpolation(cam_data, interp)

    attach_camera_video_background(
        cam_obj, meta, overlay_image=overlay_image, show_overlay=show_mask_overlay
    )

    if make_active:
        scene.camera = cam_obj

    return cam_obj, len(write_frames)


def convert_camera_rotation_mode_safe(cam_obj, target_mode: str = "QUATERNION") -> bool:
    """使用 Blender 5.3 的 obj.convert_rotation_mode（带能力检测）安全转换旋转模式。"""
    if hasattr(cam_obj, "convert_rotation_mode"):
        try:
            cam_obj.convert_rotation_mode(target_mode)
            return True
        except Exception:
            pass
    cam_obj.rotation_mode = target_mode
    return False


def apply_preview_to_target_camera(
    scene,
    solve_res: SolveResult,
    meta: VideoMeta,
    sparsify: bool = False,
    sparse_pos_mm: float = 1.0,
    sparse_rot_deg: float = 0.1,
    sparse_focal_mm: float = 0.15,
) -> Tuple[object, int]:
    """用户确认后将预览解正式写入目标相机 RecoveredCamera，并设为当前激活相机。"""
    cam_obj, kf_cnt = write_solve_to_camera(
        scene=scene,
        solve_res=solve_res,
        meta=meta,
        cam_name=TARGET_CAMERA_NAME,
        sparsify=sparsify,
        sparse_pos_mm=sparse_pos_mm,
        sparse_rot_deg=sparse_rot_deg,
        sparse_focal_mm=sparse_focal_mm,
        make_active=True,
    )
    return cam_obj, kf_cnt


def discard_preview_camera() -> bool:
    """清理临时预览相机 RecoveredCamera_Preview，不触动已应用相机及场景物体。"""
    import bpy

    obj = bpy.data.objects.get(PREVIEW_CAMERA_NAME)
    if obj is None:
        return False
    cam_data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if cam_data is not None and cam_data.users == 0:
        bpy.data.cameras.remove(cam_data)
    return True


def update_sparse_point_cloud_mesh(scene, points_3d: Dict[int, np.ndarray]):
    """在 CMR_Generated 集合中创建或刷新稀疏 3D 点云网格用于核对对齐效果。"""
    import bpy

    col = _ensure_generated_collection(scene)
    verts = [tuple(float(v) for v in to_f64_contiguous(pt)) for pt in points_3d.values()]
    mesh = bpy.data.meshes.get(SPARSE_CLOUD_NAME)
    if mesh is None:
        mesh = bpy.data.meshes.new(SPARSE_CLOUD_NAME)
    else:
        mesh.clear_geometry()
    mesh.from_pydata(verts, [], [])
    mesh.update()

    obj = bpy.data.objects.get(SPARSE_CLOUD_NAME)
    if obj is None:
        obj = bpy.data.objects.new(SPARSE_CLOUD_NAME, mesh)
        col.objects.link(obj)
    else:
        obj.data = mesh
        if obj.name not in col.objects:
            col.objects.link(obj)
    return obj


def update_camera_trajectory_curve(scene, solve_res: SolveResult):
    """在 CMR_Generated 集合中创建或刷新 3D 相机运镜轨迹曲线。"""
    import bpy

    col = _ensure_generated_collection(scene)
    frames = sorted(solve_res.poses.keys())
    if len(frames) < 2:
        return None

    curve_data = bpy.data.curves.get(TRAJECTORY_CURVE_NAME)
    if curve_data is None:
        curve_data = bpy.data.curves.new(TRAJECTORY_CURVE_NAME, type="CURVE")
        curve_data.dimensions = "3D"
    else:
        curve_data.splines.clear()

    spline = curve_data.splines.new("POLY")
    spline.points.add(len(frames) - 1)
    for i, f in enumerate(frames):
        loc = to_f64_contiguous(solve_res.poses[f].location)
        spline.points[i].co = (float(loc[0]), float(loc[1]), float(loc[2]), 1.0)

    obj = bpy.data.objects.get(TRAJECTORY_CURVE_NAME)
    if obj is None:
        obj = bpy.data.objects.new(TRAJECTORY_CURVE_NAME, curve_data)
        col.objects.link(obj)
    else:
        obj.data = curve_data
        if obj.name not in col.objects:
            col.objects.link(obj)
    return obj


def read_anchors_from_scene(scene, anchor_items) -> List[AnchorConstraint]:
    """只读读取用户在场景中指定的 3D 锚点物体当前世界坐标（严格转换 float64 连续数组）。"""
    import bpy

    anchors: List[AnchorConstraint] = []
    for item in anchor_items:
        obj = bpy.data.objects.get(item.object_name)
        if obj is None:
            continue
        # Blender 5.0+ mathutils.Matrix 底层为 float32 非连续缓冲，统一经 to_f64_contiguous 读取
        mw = to_f64_contiguous(obj.matrix_world)
        world_pos = to_f64_contiguous(mw[:3, 3])
        anchors.append(
            AnchorConstraint(
                anchor_id=item.anchor_id,
                object_name=item.object_name,
                track_id=int(item.track_id),
                world_position=world_pos,
                weight=float(item.weight),
            )
        )
    return anchors


def sync_tracks_to_movieclip(meta: VideoMeta, tracks: Dict[int, Track2D]) -> Tuple[str, int]:
    """将插件追踪轨迹同步写入 Blender 原生 MovieClip（供 Clip 编辑器可视化核查与互通）。"""
    clip = _get_or_load_movieclip(meta.filepath)
    tr_tracks = clip.tracking.tracks

    # 清理此前由本插件创建的 CMR_ 轨迹，不删用户手动建的原生轨迹
    to_remove = [t for t in tr_tracks if t.name.startswith("CMR_T")]
    for t in to_remove:
        tr_tracks.remove(t)

    w, h = float(max(meta.width, 1)), float(max(meta.height, 1))
    synced = 0
    for tid, tr in tracks.items():
        af = tr.active_frames()
        if not af:
            continue
        first_f = af[0]
        new_t = tr_tracks.new(name=f"CMR_T{tid:04d}", frame=int(first_f))
        new_t.lock = bool(tr.is_locked or tr.is_anchor)
        for f in af:
            obs = tr.observations[f]
            # 像素左上角原点 -> Blender MovieClip 归一化左下角原点
            nx = float(obs.x / w)
            ny = float(1.0 - obs.y / h)
            new_t.markers.insert_frame(frame=int(f), co=(nx, ny))
        synced += 1

    return clip.name, synced


def export_trajectory_file(solve_res: SolveResult, filepath: str) -> int:
    """导出恢复的相机轨迹（支持 .json 与 .csv 格式）。"""
    frames = sorted(solve_res.poses.keys())
    ext = os.path.splitext(filepath)[1].lower()
    fe = solve_res.focal_estimate

    if ext == ".csv":
        with open(filepath, "w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow([
                "frame", "loc_x", "loc_y", "loc_z",
                "r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22",
                "focal_mm", "fov_h_deg", "reproj_err_px",
            ])
            for f in frames:
                p = solve_res.poses[f]
                loc = to_f64_contiguous(p.location)
                R = to_f64_contiguous(p.rotation_mat)
                writer.writerow([
                    f,
                    f"{loc[0]:.6f}", f"{loc[1]:.6f}", f"{loc[2]:.6f}",
                    *(f"{float(v):.6f}" for v in R.ravel()),
                    f"{p.focal_mm:.4f}",
                    f"{fe.fov_h_deg(f):.4f}",
                    f"{p.reproj_error_px:.4f}",
                ])
        return len(frames)

    payload = {
        "density_tier": solve_res.density_tier,
        "sensor_width_mm": fe.sensor_width_mm,
        "image_size": [fe.image_width_px, fe.image_height_px],
        "principal_point_px": list(fe.principal_point_px),
        "focal_source": fe.source,
        "focal_confidence": fe.confidence,
        "mean_reproj_error_px": solve_res.mean_reproj_error_px,
        "max_reproj_error_px": solve_res.max_reproj_error_px,
        "frames": [
            {
                "frame": f,
                "location": [float(v) for v in to_f64_contiguous(solve_res.poses[f].location)],
                "rotation_mat": [
                    [float(c) for c in row]
                    for row in to_f64_contiguous(solve_res.poses[f].rotation_mat)
                ],
                "focal_mm": float(solve_res.poses[f].focal_mm),
                "reproj_error_px": float(solve_res.poses[f].reproj_error_px),
            }
            for f in frames
        ],
    }
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    return len(frames)
