# -*- coding: utf-8 -*-
"""Blender 5.3 N 面板（分类名「运镜还原」）、PropertyGroup 与 Operators 模块。

严格遵守 Blender 5.3 API 规范：
1. PropertyGroup 不覆写也不依赖默认只读的 name 属性，所有条目均使用显式自定义字段；
2. 只读计算属性显式声明 options={'READ_ONLY'} 且仅定义 get（绝不出现只写 set 无 get）；
3. 绝不使用 scene["xxx"] 字典方式访问 RNA 属性；
4. 所有操作符支持 Ctrl+Z 撤销（bl_options={'REGISTER', 'UNDO'}）、后台模式（blender -b）安全运行、
   进度条反馈与可操作的简体中文报错提示。
"""

from __future__ import annotations

import os
import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .anchor_alignment import align_solve_to_reference, create_reference_snapshot
from .blender_bridge import (
    MASK_OVERLAY_IMAGE_NAME,
    PREVIEW_CAMERA_NAME,
    TARGET_CAMERA_NAME,
    apply_preview_to_target_camera,
    attach_camera_video_background,
    discard_preview_camera,
    export_trajectory_file,
    read_anchors_from_scene,
    sync_tracks_to_movieclip,
    update_camera_trajectory_curve,
    update_mask_overlay_image,
    update_sparse_point_cloud_mesh,
    write_solve_to_camera,
)
from .camera_solve import solve_camera_motion
from .deps_and_state import (
    check_dependencies,
    get_install_guide_zh,
    get_session,
)
from .dynamic_mask import (
    clear_manual_mask_edits,
    compute_dynamic_masks,
    export_mask_sequence,
    import_mask_sequence,
    paint_manual_mask_brush,
)
from .feature_tracking import apply_mask_to_tracks
from .focal_estimation import (
    estimate_focal_and_zoom,
    export_focal_curve_csv,
    focal_mm_to_fov_h_deg,
    import_focal_curve_csv,
)
from .smoothing import smooth_solve_result
from .track_density import DENSITY_ENUM_ITEMS, TIER_LABEL_ZH, apply_density_tier
from .video_io import load_video_frames, read_video_metadata

_IN_TIER_CALLBACK = False


# ---------------------------------------------------------------------------
# 内部辅助：读取偏好设置与执行完整求解闭环
# ---------------------------------------------------------------------------

def _get_addon_prefs(context):
    addon_key = __package__.split(".")[0]
    addons = getattr(context.preferences, "addons", None)
    if addons and addon_key in addons:
        return addons[addon_key].preferences
    return None


def _sync_anchor_flags_on_tracks(scene, session) -> list:
    """将 UI 锚点列表与 session.tracks 的 is_anchor 标记保持同步。"""
    props = scene.cmr_props
    anchors = read_anchors_from_scene(scene, props.anchors)
    anchor_tids = {a.track_id: a.object_name for a in anchors}
    for tid, tr in session.tracks.items():
        if tid in anchor_tids:
            tr.is_anchor = True
            tr.anchor_object_name = anchor_tids[tid]
        else:
            tr.is_anchor = False
            tr.anchor_object_name = ""
    return anchors


def _make_progress_cb(context):
    if bpy.app.background:
        return None
    wm = context.window_manager
    return lambda frac: wm.progress_update(int(max(0.0, min(1.0, frac)) * 100.0))


def _execute_solve_pipeline(context, target_tier: str, recompute_focal: bool = False):
    """统一的追踪挡位整理 -> 焦距识别 -> 相机求解 -> Sim(3) 对齐 -> 预览写入流水线。"""
    scene = context.scene
    props = scene.cmr_props
    session = get_session(scene)

    if session.video_meta is None or not session.frames_gray:
        raise RuntimeError("请先导入视频并加载视频帧，再执行运镜求解。")

    anchors = _sync_anchor_flags_on_tracks(scene, session)

    # 1. 若尚未生成遮罩则按当前遮罩模式自动计算
    if session.mask_result is None:
        prefs = _get_addon_prefs(context)
        model_path = prefs.semantic_model_path if prefs else ""
        session.mask_result = compute_dynamic_masks(
            frames_gray=session.frames_gray,
            frames_rgb=session.frames_rgb,
            mode=props.mask_mode,
            sensitivity=props.mask_sensitivity,
            dilate_px=props.mask_dilate_px,
            min_area_px=props.mask_min_area_px,
            semantic_model_path=model_path,
            existing_result=None,
            preserve_manual=True,
        )

    # 2. 按三挡插针密度组织追踪点（增量补点或质量评分减点）
    next_id, tier_rep, warned_anchors = apply_density_tier(
        frames_gray=session.frames_gray,
        tracks=session.tracks,
        next_track_id=session.next_track_id,
        target_tier=target_tier,
        width=session.video_meta.width,
        height=session.video_meta.height,
        mask_result=session.mask_result,
        anchors=anchors,
        target_low=props.target_points_low,
        target_medium=props.target_points_medium,
        target_high=props.target_points_high,
    )
    session.next_track_id = next_id
    session.current_density = target_tier
    session.pending_mask_anchor_ids = warned_anchors

    # 3. 焦距识别与变焦曲线估计（切挡时默认锁定基准焦距，除非用户解除锁定或手动重算）
    lock_ref_focal = bool(props.lock_focal_to_reference and session.reference is not None and not recompute_focal)
    cx = session.video_meta.width * 0.5 + props.principal_offset_x
    cy = session.video_meta.height * 0.5 + props.principal_offset_y

    if recompute_focal or session.focal_estimate is None or lock_ref_focal:
        focal_est = estimate_focal_and_zoom(
            meta=session.video_meta,
            tracks=session.tracks,
            frames_gray=session.frames_gray,
            sensor_width_mm=props.sensor_width_mm,
            allow_auto_focal=props.auto_focal_zoom,
            allow_zoom=(props.auto_focal_zoom and props.allow_zoom),
            manual_focal_mm=props.manual_focal_mm,
            principal_point_px=(cx, cy),
            k1=props.distortion_k1,
            k2=props.distortion_k2,
            locked_reference=session.reference.focal_estimate if session.reference else None,
            lock_to_reference=lock_ref_focal,
        )
        session.focal_estimate = focal_est
    else:
        focal_est = session.focal_estimate

    # 4. 相机位姿求解与联合 BA
    known_pair = None
    if props.use_known_scale and props.scale_track_a > 0 and props.scale_track_b > 0:
        known_pair = (int(props.scale_track_a), int(props.scale_track_b), float(props.known_real_distance_m))

    raw_solve = solve_camera_motion(
        meta=session.video_meta,
        tracks=session.tracks,
        focal_est=focal_est,
        density_tier=target_tier,
        anchors=anchors,
        reference=session.reference,
        allow_zoom_ba=(props.auto_focal_zoom and props.allow_zoom),
        lock_focal_to_ref=lock_ref_focal,
        target_median_depth=props.default_scene_depth_m,
        known_distance_pair=known_pair,
        solver_backend=props.solver_backend,
        progress_cb=_make_progress_cb(context),
    )

    # 5. 对齐保持：Sim(3) 配准回对齐基准 + 容差校验与超差自动回退
    aligned_solve, align_rep = align_solve_to_reference(
        new_solve=raw_solve,
        reference=session.reference,
        tracks=session.tracks,
        anchors=anchors,
        tol_pos_mm=props.tol_pos_mm,
        tol_rot_deg=props.tol_rot_deg,
        tol_anchor_px=props.tol_anchor_px,
        tol_focal_pct=props.tol_focal_pct,
        auto_rollback=props.auto_rollback_on_exceed,
    )
    session.preview_solve = aligned_solve
    session.focal_estimate = aligned_solve.focal_estimate
    session.last_alignment = align_rep

    # 首次求解且尚未建立基准时自动创建初始基准快照
    if session.reference is None:
        session.reference = create_reference_snapshot(
            aligned_solve,
            session.video_meta.frame_start,
            session.video_meta.frame_end,
            session.video_meta.frame_step,
            anchors=anchors,
        )

    # 6. 结果隔离写入临时预览相机 RecoveredCamera_Preview
    overlay_img = (
        update_mask_overlay_image(session.frames_rgb, session.mask_result, scene.frame_current)
        if props.show_mask_overlay else None
    )
    write_solve_to_camera(
        scene=scene,
        solve_res=aligned_solve,
        meta=session.video_meta,
        cam_name=PREVIEW_CAMERA_NAME,
        sparsify=props.enable_sparsify,
        sparse_pos_mm=props.sparse_pos_mm,
        sparse_rot_deg=props.sparse_rot_deg,
        sparse_focal_mm=props.sparse_focal_mm,
        make_active=False,
        show_mask_overlay=props.show_mask_overlay,
        overlay_image=overlay_img,
    )
    if props.generate_sparse_cloud:
        update_sparse_point_cloud_mesh(scene, aligned_solve.points_3d)
    if props.generate_trajectory_curve:
        update_camera_trajectory_curve(scene, aligned_solve)

    # 同步只读显示缓存字段
    props.last_status_msg = align_rep.message or tier_rep.warning_msg or "求解完成，结果已写入预览相机。"
    return aligned_solve, align_rep, tier_rep


# ---------------------------------------------------------------------------
# PropertyGroup 定义（不依赖默认只读 name，READ_ONLY 属性显式声明）
# ---------------------------------------------------------------------------

class CMRAnchorItem(bpy.types.PropertyGroup):
    """3D 锚点与 2D 追踪点绑定条目。"""
    anchor_id: StringProperty(name="锚点编号", default="A1")
    object_name: StringProperty(name="场景3D物体", description="场景中已搭建的 3D 空物体/标记点名称", default="")
    track_id: IntProperty(name="2D追踪点ID", default=1, min=1)
    weight: FloatProperty(name="约束权重", default=25.0, min=1.0, max=200.0)


def _on_density_tier_update(self, context):
    """当用户点击主面板「低 / 中 / 高」单选框时，若已有会话则自动一键切换并重算。"""
    global _IN_TIER_CALLBACK
    if _IN_TIER_CALLBACK or not self.auto_resolve_on_tier_change:
        return
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    session = get_session(scene)
    if session.video_meta is None or not session.frames_gray or session.preview_solve is None:
        return
    _IN_TIER_CALLBACK = True
    try:
        bpy.ops.cmr.switch_density_tier(target_tier=self.density_tier)
    except Exception:
        pass
    finally:
        _IN_TIER_CALLBACK = False


def _on_overlay_toggle(self, context):
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    session = get_session(scene)
    if session.video_meta is None or not session.frames_rgb:
        return
    overlay_img = (
        update_mask_overlay_image(session.frames_rgb, session.mask_result, scene.frame_current)
        if self.show_mask_overlay else None
    )
    for cname in (PREVIEW_CAMERA_NAME, TARGET_CAMERA_NAME):
        cam = bpy.data.objects.get(cname)
        if cam is not None and cam.type == "CAMERA":
            attach_camera_video_background(
                cam, session.video_meta, overlay_image=overlay_img, show_overlay=self.show_mask_overlay
            )


def _get_readonly_fov_h(self) -> float:
    """只读计算属性：当前帧水平视角 FOV（度）。"""
    sc = self.id_data
    session = get_session(sc)
    if session.focal_estimate is not None:
        f = getattr(sc, "frame_current", session.focal_estimate.frames[0])
        if f not in session.focal_estimate.focal_mm:
            f = min(session.focal_estimate.frames, key=lambda x: abs(x - f))
        return session.focal_estimate.fov_h_deg(f)
    return focal_mm_to_fov_h_deg(self.manual_focal_mm, self.sensor_width_mm)


def _get_readonly_focal_35mm(self) -> float:
    """只读计算属性：当前帧 35mm 等效焦距（mm）。"""
    sc = self.id_data
    session = get_session(sc)
    if session.focal_estimate is not None:
        f = getattr(sc, "frame_current", session.focal_estimate.frames[0])
        if f not in session.focal_estimate.focal_mm:
            f = min(session.focal_estimate.frames, key=lambda x: abs(x - f))
        return session.focal_estimate.focal_35mm_eq(f)
    return float(self.manual_focal_mm * (36.0 / max(self.sensor_width_mm, 1e-6)))


class CMRSceneProperties(bpy.types.PropertyGroup):
    """场景级参数持久化容器（无场景字典访问，无只写 set 属性）。"""

    # 1. 视频输入（严格只读源视频）
    video_filepath: StringProperty(
        name="视频文件",
        description="输入源视频路径（MP4 / MOV / AVI），插件全程严格只读不修改原文件",
        subtype="FILE_PATH",
        default="",
    )
    frame_start: IntProperty(name="起始帧", default=1, min=1)
    frame_end: IntProperty(name="结束帧", default=100, min=1)
    frame_step: IntProperty(name="抽帧步长", default=1, min=1, max=30)

    # 2. 动态物体遮罩
    mask_mode: EnumProperty(
        name="遮罩模式",
        items=[
            ("MOVING_DYNAMIC", "仅遮罩运动中的动态物体", "默认：仅排除存在运动不一致的动态目标，保留静止人物/静物"),
            ("ALL_DYNAMIC_CLASS", "遮罩全部动态类别", "遮罩所有检测到的动态类别（未装语义模型时降级高灵敏运动遮罩）"),
            ("OFF", "关闭遮罩", "关闭自动动态物体遮罩"),
        ],
        default="MOVING_DYNAMIC",
    )
    mask_sensitivity: FloatProperty(name="遮罩灵敏度", default=0.55, min=0.05, max=1.0, subtype="FACTOR")
    mask_dilate_px: IntProperty(name="遮罩膨胀(像素)", default=8, min=0, max=64)
    mask_min_area_px: IntProperty(name="最小连通面积(像素)", default=300, min=16, max=50000)
    show_mask_overlay: BoolProperty(
        name="显示红色遮罩叠加",
        description="在相机画面叠加半透明红色动态遮罩以便人工核查与修补",
        default=False,
        update=_on_overlay_toggle,
    )
    brush_mode: EnumProperty(
        name="修补画笔",
        items=[("ADD", "增加遮罩", "手动涂抹增加遮罩区域"), ("ERASE", "擦除遮罩", "手动擦除误判遮罩区域")],
        default="ADD",
    )
    brush_radius_px: IntProperty(name="画笔半径(像素)", default=24, min=4, max=200)
    mask_io_dir: StringProperty(name="遮罩序列目录", subtype="DIR_PATH", default="")

    # 3. 插针密度三挡切换（主界面仅暴露三挡单选，不暴露连续滑块）
    density_tier: EnumProperty(
        name="插针密度",
        description="三挡追踪点密度，求解后可随时切换且通过 Sim(3) 保持对齐度",
        items=DENSITY_ENUM_ITEMS,
        default="MEDIUM",
        update=_on_density_tier_update,
    )
    auto_resolve_on_tier_change: BoolProperty(
        name="切挡时自动重算",
        description="点击低/中/高单选框后立即按新挡位整理点并重新求解",
        default=True,
    )
    show_advanced_density: BoolProperty(name="高级设置（各挡目标点数）", default=False)
    target_points_low: IntProperty(name="低挡目标点数", default=30, min=12, max=80)
    target_points_medium: IntProperty(name="中挡目标点数", default=80, min=30, max=160)
    target_points_high: IntProperty(name="高挡目标点数", default=180, min=80, max=500)
    pin_track_id: IntProperty(name="指定轨迹ID", default=1, min=1)

    # 4. 焦距识别与自动变焦
    auto_focal_zoom: BoolProperty(
        name="自动识别并自动变焦",
        description="自动识别视频焦距及拍摄过程中的变焦曲线 f(t) 并写入相机 lens 关键帧",
        default=True,
    )
    allow_zoom: BoolProperty(
        name="允许变焦（关闭则锁定单一焦距）",
        description="开启时求解逐帧焦距 f(t)；遇推拉/变焦歧义时可关闭以锁定恒定焦距",
        default=True,
    )
    lock_focal_to_reference: BoolProperty(
        name="切挡/改遮罩时锁定基准焦距",
        description="默认锁定对齐基准焦距曲线不重算，确保跨挡位对齐一致",
        default=True,
    )
    manual_focal_mm: FloatProperty(name="手动焦距(mm)", default=35.0, min=8.0, max=400.0)
    sensor_width_mm: FloatProperty(name="传感器宽度(mm)", default=36.0, min=4.0, max=100.0)
    principal_offset_x: FloatProperty(name="主点偏移X(px)", default=0.0, min=-500.0, max=500.0)
    principal_offset_y: FloatProperty(name="主点偏移Y(px)", default=0.0, min=-500.0, max=500.0)
    distortion_k1: FloatProperty(name="径向畸变 k1", default=0.0, min=-1.0, max=1.0)
    distortion_k2: FloatProperty(name="径向畸变 k2", default=0.0, min=-1.0, max=1.0)
    focal_csv_path: StringProperty(name="焦距曲线CSV", subtype="FILE_PATH", default="")

    # Blender 5.0+ 只读计算属性（显式 options={'READ_ONLY'} + get）
    readonly_fov_h_deg: FloatProperty(
        name="水平视角 FOV(°)",
        options={"READ_ONLY"},
        get=_get_readonly_fov_h,
    )
    readonly_focal_35mm: FloatProperty(
        name="35mm等效焦距(mm)",
        options={"READ_ONLY"},
        get=_get_readonly_focal_35mm,
    )

    # 5. 对齐保持、3D 锚点与尺度设置
    anchors: CollectionProperty(type=CMRAnchorItem)
    active_anchor_index: IntProperty(name="选中锚点索引", default=0, min=0)
    new_anchor_obj: StringProperty(name="锚点3D物体名", default="")
    new_anchor_track_id: IntProperty(name="锚点2D轨迹ID", default=1, min=1)
    tol_pos_mm: FloatProperty(name="位置容差(mm)", default=2.0, min=0.05, max=200.0)
    tol_rot_deg: FloatProperty(name="旋转容差(°)", default=0.2, min=0.01, max=10.0)
    tol_anchor_px: FloatProperty(name="锚点误差容差(px)", default=1.0, min=0.05, max=20.0)
    tol_focal_pct: FloatProperty(name="焦距偏差容差(%)", default=1.0, min=0.05, max=25.0)
    auto_rollback_on_exceed: BoolProperty(
        name="超差自动回退基准解",
        description="当新解偏差超出对齐容差时自动回退至对齐基准解",
        default=True,
    )
    default_scene_depth_m: FloatProperty(name="默认参考深度(m)", default=5.0, min=0.5, max=200.0)
    use_known_scale: BoolProperty(name="使用已知两点距离标定真实尺度", default=False)
    scale_track_a: IntProperty(name="标尺轨迹A", default=1, min=1)
    scale_track_b: IntProperty(name="标尺轨迹B", default=2, min=1)
    known_real_distance_m: FloatProperty(name="已知真实距离(m)", default=2.0, min=0.01, max=1000.0)

    # 6. P1 平滑、抽稀、可视化与后端
    smooth_pose_strength: FloatProperty(name="运镜平滑强度", default=0.0, min=0.0, max=1.0, subtype="FACTOR")
    smooth_focal_strength: FloatProperty(name="焦距平滑强度", default=0.0, min=0.0, max=1.0, subtype="FACTOR")
    enable_sparsify: BoolProperty(name="启用关键帧稀疏化", default=False)
    sparse_pos_mm: FloatProperty(name="抽稀位置阈值(mm)", default=1.0, min=0.05, max=50.0)
    sparse_rot_deg: FloatProperty(name="抽稀旋转阈值(°)", default=0.1, min=0.01, max=5.0)
    sparse_focal_mm: FloatProperty(name="抽稀焦距阈值(mm)", default=0.15, min=0.01, max=10.0)
    generate_sparse_cloud: BoolProperty(name="生成稀疏3D点云", default=True)
    generate_trajectory_curve: BoolProperty(name="生成相机轨迹曲线", default=True)
    solver_backend: EnumProperty(
        name="求解后端",
        items=[
            ("INTERNAL", "内置遮罩感知求解器", "默认：纯NumPy/可选OpenCV，支持遮罩、变焦与Sim(3)"),
            ("BLENDER_NATIVE", "Blender 原生追踪(探测)", "先通过 get_rna_type() 探测原生接口"),
            ("COLMAP", "外部 COLMAP(预留接口)", "调用外部 COLMAP 管线接口"),
        ],
        default="INTERNAL",
    )
    export_traj_path: StringProperty(name="轨迹导出路径", subtype="FILE_PATH", default="")
    last_status_msg: StringProperty(name="状态信息", default="等待导入视频")


class CMRAddonPreferences(bpy.types.AddonPreferences):
    """插件偏好设置：依赖自检、用户确认后加载 site-packages 与模型路径。"""
    bl_idname = __package__.split(".")[0]

    allow_user_site_packages: BoolProperty(
        name="允许加载用户 site-packages（需手动确认）",
        description="Blender 5.1+ 默认隔离用户目录；仅在勾选本项后才将用户 site-packages 加入 sys.path",
        default=False,
    )
    extra_site_packages_dir: StringProperty(
        name="自定义额外依赖目录",
        subtype="DIR_PATH",
        default="",
    )
    semantic_model_path: StringProperty(
        name="可选实例分割模型路径（YOLO .pt）",
        description="留空则使用内置零依赖光流+RANSAC动态遮罩",
        subtype="FILE_PATH",
        default="",
    )

    def draw(self, context):
        layout = self.layout
        layout.label(text="依赖策略（严格遵循 Blender 5.1+ 隔离规范）", icon="PREFERENCES")
        layout.prop(self, "allow_user_site_packages")
        layout.prop(self, "extra_site_packages_dir")
        layout.prop(self, "semantic_model_path")
        layout.operator("cmr.check_dependencies", text="立即自检依赖并显示安装指引", icon="CHECKMARK")
        st = check_dependencies(self.allow_user_site_packages, self.extra_site_packages_dir)
        box = layout.box()
        box.label(text=st.summary_zh())
        for line in get_install_guide_zh().splitlines():
            box.label(text=line)


# ---------------------------------------------------------------------------
# Operators（全部支持 Ctrl+Z 撤销与后台模式安全运行）
# ---------------------------------------------------------------------------

class CMR_OT_CheckDependencies(bpy.types.Operator):
    bl_idname = "cmr.check_dependencies"
    bl_label = "自检依赖环境"
    bl_description = "检测 OpenCV / SciPy / YOLO / FFmpeg 状态，缺失时提供安全降级与安装指引"
    bl_options = {"REGISTER"}

    def execute(self, context):
        prefs = _get_addon_prefs(context)
        allow = prefs.allow_user_site_packages if prefs else False
        extra = prefs.extra_site_packages_dir if prefs else ""
        st = check_dependencies(allow, extra)
        session = get_session(context.scene)
        session.dep_status = st
        self.report({"INFO"}, st.summary_zh())
        return {"FINISHED"}


class CMR_OT_LoadVideo(bpy.types.Operator):
    bl_idname = "cmr.load_video"
    bl_label = "导入并读取视频帧"
    bl_description = "严格只读导入视频元信息与采样帧，绝不转码或修改原视频时间轴"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        props = scene.cmr_props
        session = get_session(scene)
        try:
            if not props.video_filepath:
                raise ValueError("请先在面板中选择视频文件路径（MP4 / MOV / AVI）。")
            path = bpy.path.abspath(props.video_filepath)
            prefs = _get_addon_prefs(context)
            st = check_dependencies(
                prefs.allow_user_site_packages if prefs else False,
                prefs.extra_site_packages_dir if prefs else "",
            )
            session.dep_status = st

            meta = read_video_metadata(path, prefer_cv2=st.has_cv2)
            # 若结束帧超过总帧数或刚导入，自动对齐到有效范围
            if props.frame_start < 1 or props.frame_start > meta.total_frames:
                props.frame_start = 1
            if props.frame_end <= props.frame_start or props.frame_end > meta.total_frames:
                props.frame_end = meta.total_frames

            wm = context.window_manager
            if not bpy.app.background:
                wm.progress_begin(0, 100)
            try:
                rgb_map, gray_map, backend = load_video_frames(
                    meta,
                    frame_start=props.frame_start,
                    frame_end=props.frame_end,
                    frame_step=props.frame_step,
                    prefer_cv2=st.has_cv2,
                    progress_cb=_make_progress_cb(context),
                )
            finally:
                if not bpy.app.background:
                    wm.progress_end()

            session.video_meta = meta
            session.frames_rgb = rgb_map
            session.frames_gray = gray_map
            # 切换视频源时重置衍生数据层（不改动原视频）
            session.mask_result = None
            session.tracks.clear()
            session.next_track_id = 1
            session.focal_estimate = None
            session.preview_solve = None
            session.last_alignment = None

            msg = (
                f"已只读导入：{meta.width}x{meta.height} @ {meta.fps:.2f}fps，"
                f"总 {meta.total_frames} 帧（采样 {len(gray_map)} 帧，解码后端：{backend}）。"
            )
            props.last_status_msg = msg
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"视频导入失败：{exc}")
            return {"CANCELLED"}


class CMR_OT_ComputeDynamicMask(bpy.types.Operator):
    bl_idname = "cmr.compute_dynamic_mask"
    bl_label = "生成 / 重算动态遮罩"
    bl_description = "为每帧生成与视频同分辨率、同帧号的动态物体二值遮罩，默认保留手动修补"
    bl_options = {"REGISTER", "UNDO"}

    preserve_manual: BoolProperty(name="保留手动修补", default=True)

    def execute(self, context):
        scene = context.scene
        props = scene.cmr_props
        session = get_session(scene)
        try:
            if not session.frames_gray:
                raise RuntimeError("请先导入视频帧。")
            prefs = _get_addon_prefs(context)
            model_path = prefs.semantic_model_path if prefs else ""

            wm = context.window_manager
            if not bpy.app.background:
                wm.progress_begin(0, 100)
            try:
                mask_res = compute_dynamic_masks(
                    frames_gray=session.frames_gray,
                    frames_rgb=session.frames_rgb,
                    mode=props.mask_mode,
                    sensitivity=props.mask_sensitivity,
                    dilate_px=props.mask_dilate_px,
                    min_area_px=props.mask_min_area_px,
                    semantic_model_path=model_path,
                    existing_result=session.mask_result,
                    preserve_manual=self.preserve_manual,
                    progress_cb=_make_progress_cb(context),
                )
            finally:
                if not bpy.app.background:
                    wm.progress_end()

            session.mask_result = mask_res
            anchors = _sync_anchor_flags_on_tracks(scene, session)
            excluded_cnt, warned_anchors = apply_mask_to_tracks(session.tracks, mask_res, anchors)
            session.pending_mask_anchor_ids = warned_anchors

            if props.show_mask_overlay:
                update_mask_overlay_image(session.frames_rgb, mask_res, scene.frame_current)

            info = (
                f"遮罩完成（后端：{mask_res.backend_used}），平均覆盖率 {mask_res.coverage_ratio * 100:.1f}%，"
                f"已排除轨迹 {excluded_cnt} 条。"
            )
            if mask_res.warning_msg:
                self.report({"WARNING"}, mask_res.warning_msg)
            if warned_anchors:
                warn_txt = f"警告：3D 锚点 {', '.join(warned_anchors)} 落入动态遮罩内，已保护未删，请确认！"
                self.report({"WARNING"}, warn_txt)
                if not bpy.app.background:
                    bpy.ops.cmr.confirm_masked_anchors("INVOKE_DEFAULT")
            else:
                self.report({"INFO"}, info)
            props.last_status_msg = info
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"动态遮罩生成失败：{exc}")
            return {"CANCELLED"}


class CMR_OT_ConfirmMaskedAnchors(bpy.types.Operator):
    """当 3D 锚点落入动态遮罩时弹窗告警并让用户确认处理方式。"""
    bl_idname = "cmr.confirm_masked_anchors"
    bl_label = "3D 锚点落入遮罩告警确认"
    bl_options = {"REGISTER", "UNDO"}

    action_mode: EnumProperty(
        name="处理策略",
        items=[
            ("KEEP_ANCHOR", "保留锚点强约束（推荐：锚点在静物上）", "忽略该处的遮罩误判，保持锚点钉住场景"),
            ("UNMASK_ANCHOR", "自动擦除锚点附近遮罩", "在手动修补层擦除锚点周围遮罩像素"),
        ],
        default="KEEP_ANCHOR",
    )

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        session = get_session(context.scene)
        col = self.layout.column(align=True)
        col.label(text="以下 3D 锚点观测位置落入了动态遮罩内部：", icon="ERROR")
        col.label(text=", ".join(session.pending_mask_anchor_ids) or "无")
        col.separator()
        col.prop(self, "action_mode")

    def execute(self, context):
        session = get_session(context.scene)
        if self.action_mode == "UNMASK_ANCHOR" and session.mask_result is not None:
            anchors = read_anchors_from_scene(context.scene, context.scene.cmr_props.anchors)
            for a in anchors:
                if a.anchor_id in session.pending_mask_anchor_ids and a.track_id in session.tracks:
                    for f, obs in session.tracks[a.track_id].observations.items():
                        paint_manual_mask_brush(session.mask_result, f, obs.x, obs.y, 16, "ERASE")
        session.pending_mask_anchor_ids.clear()
        self.report({"INFO"}, "已按用户确认处理落入遮罩的 3D 锚点。")
        return {"FINISHED"}


class CMR_OT_PaintMaskBrush(bpy.types.Operator):
    """手动画笔修补遮罩（支持交互式涂抹以及脚本/后台模式直接传参修补）。"""
    bl_idname = "cmr.paint_mask_brush"
    bl_label = "画笔修补遮罩"
    bl_description = "左键涂抹增加/擦除当前帧遮罩，右键或 ESC 退出；手动修补独立保存"
    bl_options = {"REGISTER", "UNDO"}

    use_direct_stroke: BoolProperty(default=False, options={"SKIP_SAVE"})
    stroke_frame: IntProperty(default=1, min=1)
    stroke_x: FloatProperty(default=0.0)
    stroke_y: FloatProperty(default=0.0)
    stroke_radius: IntProperty(default=24, min=1)
    stroke_mode: EnumProperty(items=[("ADD", "增加", ""), ("ERASE", "擦除", "")], default="ADD")

    _painting: bool = False

    def _apply_at_mouse(self, context, event) -> None:
        scene = context.scene
        props = scene.cmr_props
        session = get_session(scene)
        if session.mask_result is None or session.video_meta is None:
            return
        region = context.region
        if region is None or region.width <= 0 or region.height <= 0:
            return
        nx = float(event.mouse_region_x) / float(region.width)
        ny = 1.0 - float(event.mouse_region_y) / float(region.height)
        px = nx * session.video_meta.width
        py = ny * session.video_meta.height
        f = scene.frame_current
        if f not in session.frames_gray:
            f = min(session.frames_gray.keys(), key=lambda x: abs(x - f))
        paint_manual_mask_brush(session.mask_result, f, px, py, props.brush_radius_px, props.brush_mode)
        update_mask_overlay_image(session.frames_rgb, session.mask_result, f)
        context.area.tag_redraw()

    def modal(self, context, event):
        if event.type in {"RIGHTMOUSE", "ESC"}:
            self.report({"INFO"}, "已结束遮罩画笔修补（手动修补层已保留）。")
            return {"FINISHED"}
        if event.type == "LEFTMOUSE":
            self._painting = (event.value == "PRESS")
            if self._painting:
                self._apply_at_mouse(context, event)
            return {"RUNNING_MODAL"}
        if event.type == "MOUSEMOVE" and self._painting:
            self._apply_at_mouse(context, event)
            return {"RUNNING_MODAL"}
        if event.type == "LEFT_BRACKET" and event.value == "PRESS":
            context.scene.cmr_props.brush_radius_px = max(4, context.scene.cmr_props.brush_radius_px - 4)
            return {"RUNNING_MODAL"}
        if event.type == "RIGHT_BRACKET" and event.value == "PRESS":
            context.scene.cmr_props.brush_radius_px = min(200, context.scene.cmr_props.brush_radius_px + 4)
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}

    def invoke(self, context, event):
        session = get_session(context.scene)
        if session.mask_result is None:
            self.report({"ERROR"}, "请先生成动态遮罩再进行手动画笔修补。")
            return {"CANCELLED"}
        if self.use_direct_stroke or bpy.app.background:
            return self.execute(context)
        context.scene.cmr_props.show_mask_overlay = True
        self._painting = False
        context.window_manager.modal_handler_add(self)
        self.report({"INFO"}, "遮罩画笔已开启：左键涂抹，[ / ] 调半径，右键或 ESC 退出。")
        return {"RUNNING_MODAL"}

    def execute(self, context):
        session = get_session(context.scene)
        if session.mask_result is None:
            self.report({"ERROR"}, "尚未生成遮罩数据。")
            return {"CANCELLED"}
        paint_manual_mask_brush(
            session.mask_result,
            self.stroke_frame,
            self.stroke_x,
            self.stroke_y,
            self.stroke_radius,
            self.stroke_mode,
        )
        return {"FINISHED"}


class CMR_OT_ClearManualMask(bpy.types.Operator):
    bl_idname = "cmr.clear_manual_mask"
    bl_label = "清除手动修补"
    bl_description = "清空全部手动画笔修补，恢复自动动态遮罩结果"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        session = get_session(context.scene)
        if session.mask_result is None:
            self.report({"WARNING"}, "当前无动态遮罩数据。")
            return {"CANCELLED"}
        clear_manual_mask_edits(session.mask_result)
        if context.scene.cmr_props.show_mask_overlay and session.frames_rgb:
            update_mask_overlay_image(session.frames_rgb, session.mask_result, context.scene.frame_current)
        self.report({"INFO"}, "已清除所有手动遮罩修补。")
        return {"FINISHED"}


class CMR_OT_ExportImportMask(bpy.types.Operator):
    bl_idname = "cmr.mask_sequence_io"
    bl_label = "遮罩序列导出/导入"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(items=[("EXPORT", "导出", ""), ("IMPORT", "导入", "")], default="EXPORT")

    def execute(self, context):
        scene = context.scene
        props = scene.cmr_props
        session = get_session(scene)
        try:
            d = bpy.path.abspath(props.mask_io_dir)
            if not d:
                raise ValueError("请先设置遮罩序列目录路径。")
            if self.action == "EXPORT":
                if session.mask_result is None:
                    raise RuntimeError("尚未生成动态遮罩，无法导出。")
                cnt = export_mask_sequence(session.mask_result, d)
                self.report({"INFO"}, f"已导出 {cnt} 帧遮罩 PNG 序列至：{d}")
            else:
                if session.video_meta is None or not session.frames_gray:
                    raise RuntimeError("请先导入视频帧再导入遮罩序列。")
                session.mask_result = import_mask_sequence(
                    d,
                    sorted(session.frames_gray.keys()),
                    session.video_meta.width,
                    session.video_meta.height,
                    existing_result=session.mask_result,
                )
                self.report({"INFO"}, f"已从 {d} 导入遮罩序列（保留手动修补）。")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"遮罩序列操作失败：{exc}")
            return {"CANCELLED"}


class CMR_OT_EstimateFocal(bpy.types.Operator):
    bl_idname = "cmr.estimate_focal"
    bl_label = "识别焦距与变焦曲线"
    bl_description = "按 EXIF -> 几何自标定与平滑变焦 -> 35mm 回退优先级自动识别焦距"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        props = scene.cmr_props
        session = get_session(scene)
        try:
            if session.video_meta is None or not session.frames_gray:
                raise RuntimeError("请先导入视频帧。")
            if not session.tracks:
                # 先按当前挡位初始化特征点供自标定使用
                anchors = _sync_anchor_flags_on_tracks(scene, session)
                session.next_track_id, _, _ = apply_density_tier(
                    session.frames_gray, session.tracks, session.next_track_id,
                    props.density_tier, session.video_meta.width, session.video_meta.height,
                    session.mask_result, anchors,
                    props.target_points_low, props.target_points_medium, props.target_points_high,
                )
            cx = session.video_meta.width * 0.5 + props.principal_offset_x
            cy = session.video_meta.height * 0.5 + props.principal_offset_y
            fe = estimate_focal_and_zoom(
                meta=session.video_meta,
                tracks=session.tracks,
                frames_gray=session.frames_gray,
                sensor_width_mm=props.sensor_width_mm,
                allow_auto_focal=props.auto_focal_zoom,
                allow_zoom=(props.auto_focal_zoom and props.allow_zoom),
                manual_focal_mm=props.manual_focal_mm,
                principal_point_px=(cx, cy),
                k1=props.distortion_k1,
                k2=props.distortion_k2,
                locked_reference=None,
                lock_to_reference=False,
            )
            session.focal_estimate = fe
            f0 = fe.focal_mm[fe.frames[0]]
            msg = f"焦距识别完成（来源：{fe.source}，置信度：{fe.confidence:.2f}，首帧 {f0:.2f}mm，变焦幅度 {fe.zoom_amplitude_pct:.1f}%）。"
            if fe.warning_msg:
                self.report({"WARNING"}, fe.warning_msg)
            else:
                self.report({"INFO"}, msg)
            props.last_status_msg = msg
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"焦距识别失败：{exc}")
            return {"CANCELLED"}


class CMR_OT_FocalCurveCSV(bpy.types.Operator):
    bl_idname = "cmr.focal_curve_csv"
    bl_label = "焦距曲线 CSV 导出/导入"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(items=[("EXPORT", "导出", ""), ("IMPORT", "导入", "")], default="EXPORT")

    def execute(self, context):
        props = context.scene.cmr_props
        session = get_session(context.scene)
        try:
            path = bpy.path.abspath(props.focal_csv_path)
            if not path:
                raise ValueError("请先指定焦距曲线 CSV 文件路径。")
            if self.action == "EXPORT":
                if session.focal_estimate is None:
                    raise RuntimeError("当前无焦距曲线可导出。")
                n = export_focal_curve_csv(session.focal_estimate, path)
                self.report({"INFO"}, f"已导出 {n} 帧焦距曲线至：{path}")
            else:
                if session.video_meta is None or not session.frames_gray:
                    raise RuntimeError("请先导入视频帧。")
                session.focal_estimate = import_focal_curve_csv(
                    path, sorted(session.frames_gray.keys()),
                    props.sensor_width_mm, session.video_meta.width, session.video_meta.height,
                )
                self.report({"INFO"}, f"已导入自定义焦距曲线：{path}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"焦距 CSV 操作失败：{exc}")
            return {"CANCELLED"}


class CMR_OT_SolveCamera(bpy.types.Operator):
    bl_idname = "cmr.solve_camera"
    bl_label = "执行相机运镜求解"
    bl_description = "自动遮罩、追踪、识别焦距与变焦并求解相机位姿，写入临时预览相机"
    bl_options = {"REGISTER", "UNDO"}

    recompute_focal: BoolProperty(name="强制重算焦距", default=False)

    def execute(self, context):
        wm = context.window_manager
        if not bpy.app.background:
            wm.progress_begin(0, 100)
        try:
            solve_res, align_rep, tier_rep = _execute_solve_pipeline(
                context, context.scene.cmr_props.density_tier, recompute_focal=self.recompute_focal
            )
            lvl = "WARNING" if (align_rep.rolled_back or tier_rep.insufficient_features) else "INFO"
            self.report(
                {lvl},
                f"求解完成[{TIER_LABEL_ZH[solve_res.density_tier]}挡 {solve_res.active_track_count}点]："
                f"均误差 {solve_res.mean_reproj_error_px:.2f}px | {align_rep.message}",
            )
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"相机求解失败：{exc}")
            return {"CANCELLED"}
        finally:
            if not bpy.app.background:
                wm.progress_end()


class CMR_OT_SwitchDensityTier(bpy.types.Operator):
    bl_idname = "cmr.switch_density_tier"
    bl_label = "切换插针密度挡位并重算"
    bl_description = "按低/中/高挡位增量增点或质量评分减点并重算，通过 Sim(3) 严格保持 3D 场景对齐"
    bl_options = {"REGISTER", "UNDO"}

    target_tier: EnumProperty(name="目标挡位", items=DENSITY_ENUM_ITEMS, default="MEDIUM")

    def execute(self, context):
        global _IN_TIER_CALLBACK
        wm = context.window_manager
        if not bpy.app.background:
            wm.progress_begin(0, 100)
        try:
            _IN_TIER_CALLBACK = True
            context.scene.cmr_props.density_tier = self.target_tier
            _IN_TIER_CALLBACK = False
            solve_res, align_rep, tier_rep = _execute_solve_pipeline(
                context, self.target_tier, recompute_focal=False
            )
            lvl = "WARNING" if (align_rep.rolled_back or tier_rep.insufficient_features) else "INFO"
            self.report(
                {lvl},
                f"已切换至「{TIER_LABEL_ZH[self.target_tier]}」挡（{solve_res.active_track_count}点，"
                f"增{tier_rep.added_count}/减{tier_rep.pruned_count}）：{align_rep.message}",
            )
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"切换插针密度失败：{exc}")
            return {"CANCELLED"}
        finally:
            _IN_TIER_CALLBACK = False
            if not bpy.app.background:
                wm.progress_end()


class CMR_OT_ToggleTrackLock(bpy.types.Operator):
    bl_idname = "cmr.toggle_track_lock"
    bl_label = "锁定/解锁追踪点 (Pin)"
    bl_description = "被锁定的追踪点在任何低/中/高挡位切换与遮罩过滤中均保持不变"
    bl_options = {"REGISTER", "UNDO"}

    track_id: IntProperty(name="轨迹ID", default=0, min=0)

    def execute(self, context):
        session = get_session(context.scene)
        tid = self.track_id if self.track_id > 0 else context.scene.cmr_props.pin_track_id
        tr = session.tracks.get(tid)
        if tr is None:
            self.report({"ERROR"}, f"未找到轨迹 ID={tid}。")
            return {"CANCELLED"}
        tr.is_locked = not tr.is_locked
        state = "已锁定(Pin)" if tr.is_locked else "已解锁"
        self.report({"INFO"}, f"轨迹 #{tid} {state}。")
        return {"FINISHED"}


class CMR_OT_SetAlignmentReference(bpy.types.Operator):
    bl_idname = "cmr.set_alignment_reference"
    bl_label = "设为对齐基准"
    bl_description = "固化当前相机位姿、焦距曲线与 3D 锚点作为基准，后续切换挡位/遮罩均向此基准配准"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        session = get_session(scene)
        src = session.preview_solve or session.applied_solve
        if src is None or session.video_meta is None:
            self.report({"ERROR"}, "尚无可用求解结果，请先完成一次求解。")
            return {"CANCELLED"}
        anchors = _sync_anchor_flags_on_tracks(scene, session)
        session.reference = create_reference_snapshot(
            src,
            session.video_meta.frame_start,
            session.video_meta.frame_end,
            session.video_meta.frame_step,
            anchors=anchors,
        )
        msg = f"已将当前解（{TIER_LABEL_ZH[src.density_tier]}挡，锚点 {len(anchors)} 个）设为对齐基准。"
        scene.cmr_props.last_status_msg = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class CMR_OT_ManageAnchor(bpy.types.Operator):
    bl_idname = "cmr.manage_anchor"
    bl_label = "添加/删除 3D 锚点"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(items=[("ADD", "添加", ""), ("REMOVE", "删除", "")], default="ADD")

    def execute(self, context):
        scene = context.scene
        props = scene.cmr_props
        session = get_session(scene)
        if self.action == "ADD":
            obj_name = props.new_anchor_obj
            if not obj_name and context.active_object is not None:
                obj_name = context.active_object.name
            if not obj_name or obj_name not in bpy.data.objects:
                self.report({"ERROR"}, "请先选择场景中的 3D 空物体/标记点或输入其准确名称。")
                return {"CANCELLED"}
            tid = int(props.new_anchor_track_id)
            if tid not in session.tracks:
                self.report({"ERROR"}, f"未找到 2D 轨迹 ID={tid}，请先执行一次追踪或检查 ID。")
                return {"CANCELLED"}
            item = props.anchors.add()
            item.anchor_id = f"A{len(props.anchors)}"
            item.object_name = obj_name
            item.track_id = tid
            props.active_anchor_index = len(props.anchors) - 1
            _sync_anchor_flags_on_tracks(scene, session)
            self.report({"INFO"}, f"已绑定 3D 锚点 {item.anchor_id}：{obj_name} <-> 轨迹 #{tid}。")
            return {"FINISHED"}

        idx = props.active_anchor_index
        if 0 <= idx < len(props.anchors):
            props.anchors.remove(idx)
            props.active_anchor_index = max(0, idx - 1)
            _sync_anchor_flags_on_tracks(scene, session)
            self.report({"INFO"}, "已移除选中 3D 锚点。")
            return {"FINISHED"}
        self.report({"WARNING"}, "没有可移除的锚点。")
        return {"CANCELLED"}


class CMR_OT_PreviewDecision(bpy.types.Operator):
    bl_idname = "cmr.preview_decision"
    bl_label = "预览结果操作（对比 / 应用 / 放弃）"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(
        items=[
            ("COMPARE", "切换对比视角", "在预览相机与目标相机间切换以直观对比对齐度"),
            ("APPLY", "应用到目标相机", "将预览结果正式写入 RecoveredCamera（不改场景其它物体）"),
            ("DISCARD", "放弃预览结果", "删除临时预览相机 RecoveredCamera_Preview"),
        ],
        default="APPLY",
    )

    def execute(self, context):
        scene = context.scene
        props = scene.cmr_props
        session = get_session(scene)

        if self.action == "COMPARE":
            prev_cam = bpy.data.objects.get(PREVIEW_CAMERA_NAME)
            tgt_cam = bpy.data.objects.get(TARGET_CAMERA_NAME)
            if prev_cam is None:
                self.report({"WARNING"}, "当前没有预览相机可供对比。")
                return {"CANCELLED"}
            if scene.camera == prev_cam and tgt_cam is not None:
                scene.camera = tgt_cam
                self.report({"INFO"}, f"已切换至目标相机：{TARGET_CAMERA_NAME}")
            else:
                scene.camera = prev_cam
                self.report({"INFO"}, f"已切换至预览相机：{PREVIEW_CAMERA_NAME}")
            return {"FINISHED"}

        if self.action == "APPLY":
            if session.preview_solve is None or session.video_meta is None:
                self.report({"ERROR"}, "尚无待应用的预览求解结果。")
                return {"CANCELLED"}
            cam_obj, kf_cnt = apply_preview_to_target_camera(
                scene,
                session.preview_solve,
                session.video_meta,
                sparsify=props.enable_sparsify,
                sparse_pos_mm=props.sparse_pos_mm,
                sparse_rot_deg=props.sparse_rot_deg,
                sparse_focal_mm=props.sparse_focal_mm,
            )
            session.applied_solve = session.preview_solve
            msg = f"已正式应用至相机 {cam_obj.name}（写入 {kf_cnt} 个关键帧，场景既有物体未被修改）。"
            props.last_status_msg = msg
            self.report({"INFO"}, msg)
            return {"FINISHED"}

        removed = discard_preview_camera()
        session.preview_solve = None
        self.report({"INFO"}, "已放弃并移除预览相机。" if removed else "当前无预览相机。")
        return {"FINISHED"}


class CMR_OT_SmoothTrajectory(bpy.types.Operator):
    bl_idname = "cmr.smooth_trajectory"
    bl_label = "应用运镜与焦距平滑"
    bl_description = "执行 SO(3) 测地旋转与平移/焦距平滑，平滑后自动重新 Sim(3) 配准防漂移"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        props = scene.cmr_props
        session = get_session(scene)
        if session.preview_solve is None or session.video_meta is None:
            self.report({"ERROR"}, "请先完成相机求解后再执行运镜平滑。")
            return {"CANCELLED"}
        anchors = _sync_anchor_flags_on_tracks(scene, session)
        smoothed, align_rep = smooth_solve_result(
            session.preview_solve,
            pose_strength=props.smooth_pose_strength,
            focal_strength=props.smooth_focal_strength,
            reference=session.reference,
            tracks=session.tracks,
            anchors=anchors,
            tol_pos_mm=props.tol_pos_mm,
            tol_rot_deg=props.tol_rot_deg,
            tol_anchor_px=props.tol_anchor_px,
            tol_focal_pct=props.tol_focal_pct,
            auto_rollback=props.auto_rollback_on_exceed,
        )
        session.preview_solve = smoothed
        session.focal_estimate = smoothed.focal_estimate
        if align_rep is not None:
            session.last_alignment = align_rep

        write_solve_to_camera(
            scene, smoothed, session.video_meta, cam_name=PREVIEW_CAMERA_NAME,
            sparsify=props.enable_sparsify,
            sparse_pos_mm=props.sparse_pos_mm,
            sparse_rot_deg=props.sparse_rot_deg,
            sparse_focal_mm=props.sparse_focal_mm,
        )
        if props.generate_trajectory_curve:
            update_camera_trajectory_curve(scene, smoothed)
        msg = align_rep.message if align_rep else "运镜平滑完成并已更新预览相机。"
        self.report({"WARNING" if (align_rep and align_rep.rolled_back) else "INFO"}, msg)
        return {"FINISHED"}


class CMR_OT_SyncClipEditor(bpy.types.Operator):
    bl_idname = "cmr.sync_clip_editor"
    bl_label = "同步轨迹到 Movie Clip 编辑器"
    bl_description = "将当前有效追踪点与锁定状态同步至 Blender 原生 Clip 编辑器"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        session = get_session(context.scene)
        if session.video_meta is None or not session.tracks:
            self.report({"ERROR"}, "尚无追踪点可同步。")
            return {"CANCELLED"}
        clip_name, cnt = sync_tracks_to_movieclip(session.video_meta, session.tracks)
        self.report({"INFO"}, f"已同步 {cnt} 条轨迹至原生影片剪辑「{clip_name}」。")
        return {"FINISHED"}


class CMR_OT_ExportTrajectory(bpy.types.Operator):
    bl_idname = "cmr.export_trajectory"
    bl_label = "导出轨迹 (JSON / CSV)"
    bl_options = {"REGISTER"}

    def execute(self, context):
        props = context.scene.cmr_props
        session = get_session(context.scene)
        src = session.applied_solve or session.preview_solve
        if src is None:
            self.report({"ERROR"}, "尚无求解轨迹可供导出。")
            return {"CANCELLED"}
        path = bpy.path.abspath(props.export_traj_path)
        if not path:
            self.report({"ERROR"}, "请先填写轨迹导出文件路径（.json 或 .csv）。")
            return {"CANCELLED"}
        n = export_trajectory_file(src, path)
        self.report({"INFO"}, f"已导出 {n} 帧相机轨迹至：{path}")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# 3D 视图 N 面板（分类名严格为 "运镜还原"）
# ---------------------------------------------------------------------------

class CMR_PT_MainPanel(bpy.types.Panel):
    bl_label = "1. 视频导入与依赖环境"
    bl_idname = "CMR_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "运镜还原"

    def draw(self, context):
        layout = self.layout
        props = context.scene.cmr_props
        session = get_session(context.scene)

        layout.prop(props, "video_filepath", text="源视频")
        row = layout.row(align=True)
        row.prop(props, "frame_start")
        row.prop(props, "frame_end")
        row.prop(props, "frame_step")

        row2 = layout.row(align=True)
        row2.operator("cmr.load_video", icon="FILE_MOVIE")
        row2.operator("cmr.check_dependencies", text="环境自检", icon="INFO")

        if session.video_meta is not None:
            m = session.video_meta
            box = layout.box()
            box.label(text=f"分辨率: {m.width}×{m.height} | 帧率: {m.fps:.2f} fps")
            box.label(text=f"总帧数: {m.total_frames} | 时长: {m.duration_sec:.2f}s | 已采样: {len(session.frames_gray)}帧")
            box.label(text=f"只读解码: {m.decoder_backend}（不改动原视频）")
        if session.dep_status is not None:
            layout.label(text=session.dep_status.summary_zh(), icon="CHECKMARK")


class CMR_PT_DynamicMaskPanel(bpy.types.Panel):
    bl_label = "2. 动态物体自动遮罩"
    bl_idname = "CMR_PT_dynamic_mask"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "运镜还原"

    def draw(self, context):
        layout = self.layout
        props = context.scene.cmr_props
        session = get_session(context.scene)

        layout.prop(props, "mask_mode")
        col = layout.column(align=True)
        col.prop(props, "mask_sensitivity", slider=True)
        col.prop(props, "mask_dilate_px")
        col.prop(props, "mask_min_area_px")

        layout.operator("cmr.compute_dynamic_mask", icon="MOD_MASK")
        layout.prop(props, "show_mask_overlay")

        box = layout.box()
        box.label(text="人工画笔修补（切挡与重算时默认保留）")
        row = box.row(align=True)
        row.prop(props, "brush_mode", expand=True)
        box.prop(props, "brush_radius_px")
        row2 = box.row(align=True)
        row2.operator("cmr.paint_mask_brush", icon="BRUSH_DATA")
        row2.operator("cmr.clear_manual_mask", icon="TRASH")

        if session.mask_result is not None:
            mr = session.mask_result
            info = layout.box()
            info.label(text=f"遮罩后端: {mr.backend_used}")
            info.label(text=f"平均覆盖率: {mr.coverage_ratio * 100:.1f}% | 排除追踪点: {mr.excluded_track_count}")
            if mr.warning_msg:
                info.label(text=mr.warning_msg, icon="ERROR")

        layout.prop(props, "mask_io_dir", text="序列目录")
        row3 = layout.row(align=True)
        op_e = row3.operator("cmr.mask_sequence_io", text="导出遮罩序列", icon="EXPORT")
        op_e.action = "EXPORT"
        op_i = row3.operator("cmr.mask_sequence_io", text="导入遮罩序列", icon="IMPORT")
        op_i.action = "IMPORT"


class CMR_PT_DensitySolvePanel(bpy.types.Panel):
    bl_label = "3. 插针密度与运镜求解"
    bl_idname = "CMR_PT_density_solve"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "运镜还原"

    def draw(self, context):
        layout = self.layout
        props = context.scene.cmr_props
        session = get_session(context.scene)

        # 主界面仅暴露「低 / 中 / 高」三挡单选框，不暴露连续点数滑块
        box = layout.box()
        box.label(text="插针密度 / 追踪点密度（低 / 中 / 高）", icon="TRACKING")
        row = box.row(align=True)
        row.prop(props, "density_tier", expand=True)
        box.prop(props, "auto_resolve_on_tier_change")

        row_adv = box.row()
        row_adv.prop(
            props, "show_advanced_density",
            icon="TRIA_DOWN" if props.show_advanced_density else "TRIA_RIGHT",
            emboss=False,
        )
        if props.show_advanced_density:
            sub = box.column(align=True)
            sub.prop(props, "target_points_low")
            sub.prop(props, "target_points_medium")
            sub.prop(props, "target_points_high")

        row_pin = layout.row(align=True)
        row_pin.prop(props, "pin_track_id")
        row_pin.operator("cmr.toggle_track_lock", text="锁定/解锁(Pin)", icon="PINNED")

        layout.prop(props, "solver_backend")
        row_go = layout.row(align=True)
        row_go.scale_y = 1.3
        row_go.operator("cmr.solve_camera", text="一键求解运镜", icon="PLAY")
        op_sw = row_go.operator("cmr.switch_density_tier", text="按当前挡位重算", icon="FILE_REFRESH")
        op_sw.target_tier = props.density_tier

        if session.preview_solve is not None:
            sr = session.preview_solve
            stat = layout.box()
            stat.label(
                text=f"当前挡位: {TIER_LABEL_ZH.get(sr.density_tier, sr.density_tier)} | 有效点数: {sr.active_track_count}"
            )
            stat.label(
                text=f"重投影误差: 均 {sr.mean_reproj_error_px:.2f} px / 最大 {sr.max_reproj_error_px:.2f} px"
            )
            if session.last_alignment is not None and session.last_alignment.aligned:
                ar = session.last_alignment
                stat.label(
                    text=f"相对基准偏差: 位置 {ar.max_pos_err_mm:.2f} mm | 旋转 {ar.max_rot_err_deg:.3f}°"
                )
            for w in sr.degeneracy_warnings:
                stat.label(text=w, icon="ERROR")


class CMR_PT_FocalPanel(bpy.types.Panel):
    bl_label = "4. 自动焦距与变焦曲线"
    bl_idname = "CMR_PT_focal"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "运镜还原"

    def draw(self, context):
        layout = self.layout
        props = context.scene.cmr_props
        session = get_session(context.scene)

        layout.prop(props, "auto_focal_zoom")
        col = layout.column(align=True)
        col.enabled = props.auto_focal_zoom
        col.prop(props, "allow_zoom")
        layout.prop(props, "lock_focal_to_reference")

        if not props.auto_focal_zoom:
            layout.prop(props, "manual_focal_mm")
        row = layout.row(align=True)
        row.prop(props, "sensor_width_mm")
        row2 = layout.row(align=True)
        row2.prop(props, "principal_offset_x")
        row2.prop(props, "principal_offset_y")
        row3 = layout.row(align=True)
        row3.prop(props, "distortion_k1")
        row3.prop(props, "distortion_k2")

        layout.operator("cmr.estimate_focal", icon="CAMERA_DATA")

        box = layout.box()
        box.label(text=f"35mm等效焦距: {props.readonly_focal_35mm:.2f} mm | 水平视角: {props.readonly_fov_h_deg:.1f}°")
        if session.focal_estimate is not None:
            fe = session.focal_estimate
            vals = list(fe.focal_mm.values())
            box.label(text=f"来源: {fe.source} | 置信度: {fe.confidence:.2f}")
            box.label(text=f"焦距范围: {min(vals):.2f} ~ {max(vals):.2f} mm | 变焦幅度: {fe.zoom_amplitude_pct:.1f}%")
            if fe.has_zoom:
                box.label(text=f"变焦区间: 第 {fe.zoom_start_frame} ~ {fe.zoom_end_frame} 帧")
            if fe.dolly_zoom_ambiguous:
                box.label(text="提示: 存在推拉/变焦歧义，可切换「允许变焦」复核", icon="ERROR")
            if fe.warning_msg:
                box.label(text=fe.warning_msg, icon="ERROR")

        layout.prop(props, "focal_csv_path", text="曲线CSV")
        row4 = layout.row(align=True)
        op_e = row4.operator("cmr.focal_curve_csv", text="导出焦距CSV", icon="EXPORT")
        op_e.action = "EXPORT"
        op_i = row4.operator("cmr.focal_curve_csv", text="导入焦距CSV", icon="IMPORT")
        op_i.action = "IMPORT"


class CMR_PT_AlignmentApplyPanel(bpy.types.Panel):
    bl_label = "5. 对齐基准、3D锚点与应用"
    bl_idname = "CMR_PT_alignment"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "运镜还原"

    def draw(self, context):
        layout = self.layout
        props = context.scene.cmr_props
        session = get_session(context.scene)

        layout.operator("cmr.set_alignment_reference", icon="SNAP_ON")
        if session.reference is not None:
            layout.label(
                text=f"基准已建立（{TIER_LABEL_ZH[session.reference.density_tier]}挡，锚点 {len(session.reference.anchors)} 个）",
                icon="LOCKED",
            )

        # 3D 锚点管理
        box = layout.box()
        box.label(text="3D 场景锚点强约束（2D轨迹 <-> 3D物体）")
        row = box.row(align=True)
        row.prop(props, "new_anchor_obj", text="3D物体")
        row.prop(props, "new_anchor_track_id", text="轨迹ID")
        row2 = box.row(align=True)
        op_a = row2.operator("cmr.manage_anchor", text="绑定锚点", icon="ADD")
        op_a.action = "ADD"
        op_r = row2.operator("cmr.manage_anchor", text="移除选中", icon="REMOVE")
        op_r.action = "REMOVE"
        for i, item in enumerate(props.anchors):
            box.label(text=f"[{item.anchor_id}] {item.object_name} <-> 轨迹 #{item.track_id} (权重 {item.weight:.0f})")

        # 对齐容差设置
        tol_box = layout.box()
        tol_box.label(text="对齐容差与回退保护")
        r1 = tol_box.row(align=True)
        r1.prop(props, "tol_pos_mm")
        r1.prop(props, "tol_rot_deg")
        r2 = tol_box.row(align=True)
        r2.prop(props, "tol_anchor_px")
        r2.prop(props, "tol_focal_pct")
        tol_box.prop(props, "auto_rollback_on_exceed")

        if session.last_alignment is not None:
            ar = session.last_alignment
            rep = layout.box()
            icon = "CHECKMARK" if ar.within_tolerance else "ERROR"
            rep.label(text=ar.message, icon=icon)
            rep.label(text=f"锚点重投影: {ar.anchor_reproj_err_px:.2f} px | 焦距偏差: {ar.max_focal_err_pct:.2f}%")

        # 预览结果隔离：对比 / 应用 / 放弃
        act = layout.box()
        act.label(text="预览结果隔离（确认后才覆盖目标相机）")
        row3 = act.row(align=True)
        op_c = row3.operator("cmr.preview_decision", text="对比", icon="VIEW_CAMERA")
        op_c.action = "COMPARE"
        op_ap = row3.operator("cmr.preview_decision", text="应用", icon="CHECKMARK")
        op_ap.action = "APPLY"
        op_d = row3.operator("cmr.preview_decision", text="放弃", icon="X")
        op_d.action = "DISCARD"

        row4 = layout.row(align=True)
        row4.prop(props, "generate_sparse_cloud")
        row4.prop(props, "generate_trajectory_curve")


class CMR_PT_SmoothingExportPanel(bpy.types.Panel):
    bl_label = "6. 平滑、抽稀、互通与导出"
    bl_idname = "CMR_PT_smoothing_export"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "运镜还原"

    def draw(self, context):
        layout = self.layout
        props = context.scene.cmr_props

        box = layout.box()
        box.label(text="运镜与焦距平滑（平滑后自动 Sim(3) 防漂移）")
        box.prop(props, "smooth_pose_strength", slider=True)
        box.prop(props, "smooth_focal_strength", slider=True)
        box.operator("cmr.smooth_trajectory", icon="SMOOTHCURVE")

        sp = layout.box()
        sp.prop(props, "enable_sparsify")
        if props.enable_sparsify:
            sp.prop(props, "sparse_pos_mm")
            sp.prop(props, "sparse_rot_deg")
            sp.prop(props, "sparse_focal_mm")

        sc = layout.box()
        sc.prop(props, "default_scene_depth_m")
        sc.prop(props, "use_known_scale")
        if props.use_known_scale:
            r = sc.row(align=True)
            r.prop(props, "scale_track_a")
            r.prop(props, "scale_track_b")
            sc.prop(props, "known_real_distance_m")

        layout.operator("cmr.sync_clip_editor", icon="TRACKING_FORWARDS")
        layout.prop(props, "export_traj_path", text="导出路径")
        layout.operator("cmr.export_trajectory", icon="EXPORT")


CLASSES = (
    CMRAnchorItem,
    CMRSceneProperties,
    CMRAddonPreferences,
    CMR_OT_CheckDependencies,
    CMR_OT_LoadVideo,
    CMR_OT_ComputeDynamicMask,
    CMR_OT_ConfirmMaskedAnchors,
    CMR_OT_PaintMaskBrush,
    CMR_OT_ClearManualMask,
    CMR_OT_ExportImportMask,
    CMR_OT_EstimateFocal,
    CMR_OT_FocalCurveCSV,
    CMR_OT_SolveCamera,
    CMR_OT_SwitchDensityTier,
    CMR_OT_ToggleTrackLock,
    CMR_OT_SetAlignmentReference,
    CMR_OT_ManageAnchor,
    CMR_OT_PreviewDecision,
    CMR_OT_SmoothTrajectory,
    CMR_OT_SyncClipEditor,
    CMR_OT_ExportTrajectory,
    CMR_PT_MainPanel,
    CMR_PT_DynamicMaskPanel,
    CMR_PT_DensitySolvePanel,
    CMR_PT_FocalPanel,
    CMR_PT_AlignmentApplyPanel,
    CMR_PT_SmoothingExportPanel,
)


def register_ui() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cmr_props = PointerProperty(type=CMRSceneProperties)


def unregister_ui() -> None:
    if hasattr(bpy.types.Scene, "cmr_props"):
        del bpy.types.Scene.cmr_props
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
