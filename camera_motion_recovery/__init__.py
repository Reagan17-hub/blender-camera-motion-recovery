# -*- coding: utf-8 -*-
"""Blender 5.3 视频相机运镜自动还原插件入口（传统插件结构 bl_info）。

安装路径（Windows 11）：
    C:\\Users\\<用户名>\\AppData\\Roaming\\Blender Foundation\\Blender\\5.3\\scripts\\addons\\camera_motion_recovery\\
或将 camera_motion_recovery 文件夹压缩为 ZIP，在 Blender 偏好设置 -> 插件 -> 从磁盘安装。
"""

from __future__ import annotations

import os
from typing import Dict, Optional

bl_info = {
    "name": "视频运镜自动还原 (Camera Motion Recovery)",
    "author": "CV & Blender Engineering",
    "version": (1, 0, 0),
    "blender": (5, 3, 0),
    "location": "3D 视图 > N 面板 > 运镜还原",
    "description": (
        "从输入视频自动还原拍摄相机运镜与逐帧变焦动画：支持动态人物自动遮罩、"
        "低/中/高三挡插针密度无漂移切换（Sim(3)+3D锚点对齐保持）及后台批处理模式。"
    ),
    "warning": "",
    "category": "Camera",
}

from .deps_and_state import clear_all_sessions, get_session
from .ui import register_ui, unregister_ui


def run_headless_pipeline(
    video_path: str,
    frame_start: int = 1,
    frame_end: int = 0,
    frame_step: int = 1,
    density_tier: str = "MEDIUM",
    mask_mode: str = "MOVING_DYNAMIC",
    auto_focal_zoom: bool = True,
    allow_zoom: bool = True,
    export_json_path: Optional[str] = None,
) -> Dict[str, object]:
    """供 blender -b --python 调用的后台批处理一键接口。"""
    import bpy

    scene = bpy.context.scene
    props = scene.cmr_props
    props.video_filepath = os.path.abspath(video_path)
    props.frame_start = max(1, int(frame_start))
    if frame_end > 0:
        props.frame_end = int(frame_end)
    props.frame_step = max(1, int(frame_step))
    props.mask_mode = mask_mode
    props.density_tier = density_tier
    props.auto_focal_zoom = bool(auto_focal_zoom)
    props.allow_zoom = bool(allow_zoom)
    props.auto_resolve_on_tier_change = False

    res = bpy.ops.cmr.load_video()
    if "FINISHED" not in res:
        raise RuntimeError("后台模式视频导入失败")
    res = bpy.ops.cmr.compute_dynamic_mask()
    if "FINISHED" not in res:
        raise RuntimeError("后台模式动态遮罩计算失败")
    res = bpy.ops.cmr.solve_camera(recompute_focal=True)
    if "FINISHED" not in res:
        raise RuntimeError("后台模式相机求解失败")
    bpy.ops.cmr.set_alignment_reference()
    bpy.ops.cmr.preview_decision(action="APPLY")

    if export_json_path:
        props.export_traj_path = os.path.abspath(export_json_path)
        bpy.ops.cmr.export_trajectory()

    session = get_session(scene)
    sr = session.applied_solve or session.preview_solve
    return {
        "density_tier": sr.density_tier if sr else "",
        "active_tracks": sr.active_track_count if sr else 0,
        "mean_reproj_error_px": sr.mean_reproj_error_px if sr else -1.0,
        "focal_source": sr.focal_estimate.source if sr else "",
        "focal_confidence": sr.focal_estimate.confidence if sr else 0.0,
        "has_zoom": sr.focal_estimate.has_zoom if sr else False,
        "mask_coverage": session.mask_result.coverage_ratio if session.mask_result else 0.0,
    }


def register() -> None:
    register_ui()


def unregister() -> None:
    clear_all_sessions()
    unregister_ui()


if __name__ == "__main__":
    register()
