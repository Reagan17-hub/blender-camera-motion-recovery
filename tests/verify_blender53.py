# -*- coding: utf-8 -*-
"""Blender 5.3 实机端到端自动化验收测试脚本。

运行方式：
    "D:\\Program Files\\blender.exe" -b --python tests/verify_blender53.py
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import numpy as np
import bpy
import mathutils
from bpy_extras.object_utils import world_to_camera_view

# 将插件父目录加入 sys.path 以便导入 camera_motion_recovery
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import camera_motion_recovery as cmr
from camera_motion_recovery.anchor_alignment import align_solve_to_reference
from camera_motion_recovery.blender_bridge import (
    PREVIEW_CAMERA_NAME,
    TARGET_CAMERA_NAME,
    _iter_id_fcurves,
)
from camera_motion_recovery.camera_solve import (
    blender_pose_to_cv_extrinsics,
    cv_extrinsics_to_blender_pose,
    project_points_cv,
)
from camera_motion_recovery.deps_and_state import (
    CameraFramePose,
    R_CV_TO_BL,
    get_session,
    to_f64_contiguous,
)
from camera_motion_recovery.focal_estimation import focal_mm_to_px
from camera_motion_recovery.video_io import _decode_frames_bpy_vse, read_video_metadata


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _render_synthetic_video(out_mp4: str, width: int = 384, height: int = 256, num_frames: int = 24):
    """合成带真实 3D 透视投影、静态前景柱子、走动人物与平滑变焦（32mm->48mm）的测试视频。

    返回 (gt_poses, gt_focals, anchor_world_pts, walker_boxes_per_frame, pillar_box_f1)。
    """
    rng = np.random.default_rng(42)
    cx, cy = width * 0.5, height * 0.5
    sw = 36.0

    # 生成静态背景墙与静态前景柱子上的高对比度 3D 纹理块（3D 锚点也在其中）
    static_patches = []
    # 背景点（Z_world ∈ [-1.5, 1.5], Y_world ≈ +8.0, X_world ∈ [-3.5, 3.5]）
    # 使用 Blender Z-up 世界系：相机在 Y ≈ 0 看向 +Y
    for gx in np.linspace(-3.6, 3.6, 11):
        for gz in np.linspace(-1.6, 1.6, 6):
            depth_y = 7.5 + float(rng.uniform(-0.8, 1.2))
            col = rng.integers(45, 240, size=3)
            static_patches.append((np.array([gx, depth_y, gz], dtype=np.float64), col, 0.16))

    # 静态前景柱子（位于左侧 X=-1.6, Y=4.2, Z∈[-1.0, 1.0]，用于验证静态前景不被误遮罩）
    pillar_pts = []
    for gz in np.linspace(-0.9, 0.9, 6):
        pt = np.array([-1.5, 4.2, gz], dtype=np.float64)
        pillar_pts.append(pt)
        static_patches.append((pt, np.array([220, 180, 60]), 0.14))

    # 明确选取 4 个非共面静态 3D 锚点
    anchor_world_pts = [
        np.array([-2.2, 7.2, 1.0], dtype=np.float64),
        np.array([2.2, 7.8, 1.0], dtype=np.float64),
        np.array([-1.5, 4.2, -0.5], dtype=np.float64),
        np.array([2.0, 6.8, -1.0], dtype=np.float64),
    ]
    for ap in anchor_world_pts:
        static_patches.append((ap, np.array([255, 255, 255]), 0.13))

    # 定义真实相机运镜轨迹（平滑横移 + 轻微弧线旋转 + 平滑连续变焦 32mm -> 48mm）
    gt_poses = {}
    gt_focals = {}
    walker_boxes = {}

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", "24", "-i", "-",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    for idx in range(num_frames):
        f = idx + 1
        t_norm = idx / max(num_frames - 1, 1)
        # 相机平移（右移 1.4m + 轻微前移 0.25m + 起伏 0.15m）
        cam_loc = np.array([
            -0.7 + 1.4 * t_norm,
            0.25 * t_norm,
            0.15 * np.sin(t_norm * np.pi),
        ], dtype=np.float64)
        # 相机注视目标点（略微随动摇镜）
        target = np.array([0.05 * np.sin(t_norm * np.pi), 7.5, 0.0], dtype=np.float64)
        fwd = target - cam_loc
        fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, world_up)
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        # Blender 相机局部轴：+X=right, +Y=up, +Z=-fwd
        R_wc_bl = np.column_stack([right, up, -fwd])

        # 平滑连续变焦 32mm -> 48mm（前 4 帧恒定 32mm，中段平滑变焦至 48mm，末 3 帧稳定）
        s_z = float(np.clip((t_norm - 0.12) / 0.72, 0.0, 1.0))
        s_z = s_z * s_z * (3.0 - 2.0 * s_z)
        f_mm = 32.0 + 16.0 * s_z
        f_px = focal_mm_to_px(f_mm, sw, width)

        pose = CameraFramePose(frame=f, location=cam_loc, rotation_mat=R_wc_bl, focal_mm=f_mm)
        gt_poses[f] = pose
        gt_focals[f] = f_mm
        R_cw, t_cw = blender_pose_to_cv_extrinsics(pose)

        # 生成柔和背景网格纹理 + 3D 投影静态方块（强角点纹理）
        img = np.full((height, width, 3), 28, dtype=np.uint8)
        # 远景网格线（投影到 Y=9.5 的墙面，保证丰富静态背景特征）
        wall_pts = []
        for wx in np.linspace(-4.5, 4.5, 19):
            for wz in np.linspace(-2.2, 2.2, 11):
                wall_pts.append([wx, 9.5, wz])
        wall_arr = np.array(wall_pts, dtype=np.float64)
        uv_w, zw = project_points_cv(wall_arr, R_cw, t_cw, f_px, cx, cy)
        for k in range(len(uv_w)):
            if zw[k] <= 0.5:
                continue
            ux, vy = int(round(uv_w[k, 0])), int(round(uv_w[k, 1]))
            if 4 <= ux < width - 4 and 4 <= vy < height - 4:
                img[vy - 2 : vy + 3, ux - 2 : ux + 3] = (95, 110, 125)
                img[vy - 1 : vy + 2, ux - 1 : ux + 2] = (175, 185, 195)

        # 绘制带深度的静态方块（按远近排序）
        ordered = sorted(static_patches, key=lambda item: -float((R_cw @ item[0] + t_cw)[2]))
        for pt3, col, sz in ordered:
            uv, z = project_points_cv(pt3.reshape(1, 3), R_cw, t_cw, f_px, cx, cy)
            if z[0] <= 0.5:
                continue
            rad = max(3, int(round(sz * f_px / z[0])))
            ux, vy = int(round(uv[0, 0])), int(round(uv[0, 1]))
            x0, x1 = max(0, ux - rad), min(width, ux + rad)
            y0, y1 = max(0, vy - rad), min(height, vy + rad)
            if x1 > x0 + 2 and y1 > y0 + 2:
                img[y0:y1, x0:x1] = col
                # 内部高对比棋盘角点利于精准 KLT 追踪
                mx, my = (x0 + x1) // 2, (y0 + y1) // 2
                img[y0:my, x0:mx] = np.clip(col * 0.45, 0, 255).astype(np.uint8)
                img[my:y1, mx:x1] = np.clip(col * 0.45, 0, 255).astype(np.uint8)

        # 绘制横向大步走动的动态人物（位于前景 Y=3.6，高速横穿画面，与相机运动明显不一致）
        wx_person = -1.2 + 2.8 * t_norm
        person_center = np.array([wx_person, 3.6, -0.1], dtype=np.float64)
        uv_p, z_p = project_points_cv(person_center.reshape(1, 3), R_cw, t_cw, f_px, cx, cy)
        pw = max(14, int(round(0.28 * f_px / max(z_p[0], 0.5))))
        ph = max(36, int(round(0.75 * f_px / max(z_p[0], 0.5))))
        px0 = max(0, int(round(uv_p[0, 0])) - pw)
        px1 = min(width, int(round(uv_p[0, 0])) + pw)
        py0 = max(0, int(round(uv_p[0, 1])) - ph)
        py1 = min(height, int(round(uv_p[0, 1])) + ph)
        walker_boxes[f] = (px0, py0, px1, py1)
        if px1 > px0 + 4 and py1 > py0 + 4:
            # 给人物服装增加条纹与亮色纹理（模拟真实衣物强特征，考验遮罩是否能真正排除！）
            img[py0:py1, px0:px1] = (210, 65, 55)
            for sy in range(py0, py1, 8):
                img[sy : min(py1, sy + 4), px0:px1] = (245, 220, 70)
            for sx in range(px0, px1, 10):
                img[py0:py1, sx : min(px1, sx + 3)] = (40, 35, 190)

        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    proc.wait()
    return gt_poses, gt_focals, anchor_world_pts, walker_boxes


def run_all_tests() -> None:
    print("=== [1/8] 注册插件并检验 Blender 5.3 API 规范 ===")
    cmr.register()
    scene = bpy.context.scene
    props = scene.cmr_props

    # 校验 READ_ONLY 属性不可写
    try:
        props.readonly_fov_h_deg = 99.0
        raise AssertionError("readonly_fov_h_deg 应为只读属性！")
    except AttributeError:
        print("  OK: READ_ONLY 属性校验通过")

    # 校验插针密度仅包含低/中/高三挡且默认中挡
    tier_items = [it.identifier for it in props.bl_rna.properties["density_tier"].enum_items]
    assert tier_items == ["LOW", "MEDIUM", "HIGH"], f"挡位枚举不符：{tier_items}"
    assert props.density_tier == "MEDIUM", f"默认挡位应为 MEDIUM，实际为 {props.density_tier}"
    print("  OK: 三挡插针密度单选枚举校验通过", tier_items)

    print("=== [2/8] 检验 OpenCV <-> Blender 坐标投影数学一致性 ===")
    test_cam_data = bpy.data.cameras.new("__proj_test")
    test_cam = bpy.data.objects.new("__proj_test", test_cam_data)
    scene.collection.objects.link(test_cam)
    scene.render.resolution_x = 640
    scene.render.resolution_y = 480
    test_cam_data.sensor_fit = "HORIZONTAL"
    test_cam_data.sensor_width = 36.0
    test_cam_data.lens = 42.0
    test_cam.location = (1.2, -3.5, 1.8)
    test_cam.rotation_euler = mathutils.Euler((1.35, 0.12, -0.38), "XYZ")
    bpy.context.view_layer.update()

    mw = to_f64_contiguous(test_cam.matrix_world)
    pose_t = CameraFramePose(1, mw[:3, 3], mw[:3, :3], 42.0)
    R_cw, t_cw = blender_pose_to_cv_extrinsics(pose_t)
    f_px = focal_mm_to_px(42.0, 36.0, 640)
    pts_test = np.array([[0.5, 4.0, 1.2], [-1.0, 5.5, 0.4], [2.1, 6.2, 2.3]], dtype=np.float64)
    uv_ours, _ = project_points_cv(pts_test, R_cw, t_cw, f_px, 320.0, 240.0)
    for k, pt in enumerate(pts_test):
        co_ndc = world_to_camera_view(scene, test_cam, mathutils.Vector(pt.tolist()))
        u_bl = co_ndc.x * 640.0
        v_bl = (1.0 - co_ndc.y) * 480.0
        err = float(np.hypot(uv_ours[k, 0] - u_bl, uv_ours[k, 1] - v_bl))
        assert err < 1e-3, f"坐标投影误差过大：{err} px"
    bpy.data.objects.remove(test_cam, do_unlink=True)
    bpy.data.cameras.remove(test_cam_data)
    print("  OK: OpenCV <-> Blender 投影误差 < 0.001 px，坐标约定 100% 精确一致")

    with tempfile.TemporaryDirectory(prefix="cmr_verify_") as td:
      try:
        mp4_path = os.path.join(td, "walk_zoom_scene.mp4")
        print("=== [3/8] 生成含走动人物 + 静态前景 + 平滑变焦(32->48mm)的测试视频 ===")
        gt_poses, gt_focals, anchor_world_pts, walker_boxes = _render_synthetic_video(mp4_path)
        sha_before = _sha256(mp4_path)

        # 在场景中预先放置用户已有建筑物（验证全程只读不改）和 4 个 3D 锚点空物体
        bpy.ops.mesh.primitive_cube_add(location=(0.0, 8.0, 0.0))
        user_building = bpy.context.active_object
        user_building.name = "UserBuilding"
        building_mat_before = to_f64_contiguous(user_building.matrix_world).copy()

        anchor_objs = []
        for idx_a, ap in enumerate(anchor_world_pts, start=1):
            emp = bpy.data.objects.new(f"Anchor_{idx_a}", None)
            emp.location = tuple(float(v) for v in ap)
            scene.collection.objects.link(emp)
            anchor_objs.append(emp)
        bpy.context.view_layer.update()

        print("=== [4/8] 测试只读视频导入（含纯 bpy VSE 保底解码校验） ===")
        meta_check = read_video_metadata(mp4_path, prefer_cv2=False)
        vse_frames = _decode_frames_bpy_vse(meta_check, 1, 5, 2)
        assert set(vse_frames.keys()) == {1, 3, 5}, f"纯bpy VSE解码帧号异常：{vse_frames.keys()}"
        assert not np.array_equal(vse_frames[1], vse_frames[5]), "纯bpy VSE解码未区分不同帧！"
        print("  OK: 纯 bpy 零依赖 VSE 帧解码校验通过")

        props.video_filepath = mp4_path
        props.frame_start = 1
        props.frame_end = 24
        props.frame_step = 1
        props.auto_resolve_on_tier_change = False
        res = bpy.ops.cmr.load_video()
        assert "FINISHED" in res
        session = get_session(scene)
        assert len(session.frames_gray) == 24
        print(f"  OK: 视频已加载（后端={session.video_meta.decoder_backend}，24帧）")

        print("=== [5/8] 测试动态人物自动遮罩、手动修补保留与 PNG 序列导入导出 ===")
        props.mask_mode = "MOVING_DYNAMIC"
        props.mask_sensitivity = 0.60
        props.mask_dilate_px = 6
        props.mask_min_area_px = 180
        res = bpy.ops.cmr.compute_dynamic_mask()
        assert "FINISHED" in res
        mr = session.mask_result
        assert mr is not None

        # 验证中段帧中，走动人物区域被有效遮罩，且非人物背景大部分未被遮罩
        hit_ratios = []
        bg_fp_ratios = []
        for f in range(4, 21):
            eff = mr.effective_mask(f)
            px0, py0, px1, py1 = walker_boxes[f]
            person_roi = eff[py0:py1, px0:px1]
            hit_ratios.append(float(person_roi.mean()))
            bg_mask = eff.copy()
            bg_mask[max(0, py0 - 15) : min(eff.shape[0], py1 + 15), max(0, px0 - 15) : min(eff.shape[1], px1 + 15)] = 0
            bg_fp_ratios.append(float(bg_mask.mean()))
        mean_hit = float(np.mean(hit_ratios))
        mean_fp = float(np.mean(bg_fp_ratios))
        print(f"  走动人物遮罩命中率={mean_hit*100:.1f}%，静态背景误遮率={mean_fp*100:.1f}%，平均覆盖率={mr.coverage_ratio*100:.1f}%")
        assert mean_hit > 0.35, f"走动人物遮罩命中率过低：{mean_hit:.2f}"
        assert mean_fp < 0.15, f"静态背景误遮率过高：{mean_fp:.2f}"

        # 测试手动修补层在重算自动遮罩时保留，并支持清除
        bpy.ops.cmr.paint_mask_brush(
            use_direct_stroke=True, stroke_frame=5, stroke_x=20.0, stroke_y=20.0, stroke_radius=8, stroke_mode="ADD"
        )
        assert int(mr.effective_mask(5)[20, 20]) == 1
        bpy.ops.cmr.compute_dynamic_mask(preserve_manual=True)
        assert int(session.mask_result.effective_mask(5)[20, 20]) == 1, "重算自动遮罩未保留手动修补！"
        bpy.ops.cmr.clear_manual_mask()
        assert int(session.mask_result.manual_add.get(5, np.zeros((1, 1))).sum()) == 0

        mask_dir = os.path.join(td, "masks")
        props.mask_io_dir = mask_dir
        assert "FINISHED" in bpy.ops.cmr.mask_sequence_io(action="EXPORT")
        assert len(os.listdir(mask_dir)) == 24
        print("  OK: 动态遮罩、手动修补持久化与序列导出校验通过")

        print("=== [6/8] 测试中挡首次求解、自动变焦识别、3D 锚点绑定与基准固化 ===")
        props.density_tier = "MEDIUM"
        props.auto_focal_zoom = True
        props.allow_zoom = True
        props.lock_focal_to_reference = True
        assert "FINISHED" in bpy.ops.cmr.solve_camera(recompute_focal=True)

        sr_med = session.preview_solve
        assert sr_med is not None
        assert bpy.data.objects.get(PREVIEW_CAMERA_NAME) is not None
        assert bpy.data.objects.get(TARGET_CAMERA_NAME) is None, "预览隔离失败：未点击应用前不应写入目标相机！"

        fe = sr_med.focal_estimate
        f_start_est = fe.focal_mm[1]
        f_end_est = fe.focal_mm[24]
        print(
            f"  中挡求解: 有效点={sr_med.active_track_count}, 均重投影误差={sr_med.mean_reproj_error_px:.2f}px, "
            f"焦距来源={fe.source}(置信度={fe.confidence:.2f}), 焦距={f_start_est:.1f}->{f_end_est:.1f}mm (真实32->48mm)"
        )
        assert sr_med.mean_reproj_error_px < 2.5, f"中挡重投影误差过高：{sr_med.mean_reproj_error_px}"
        assert f_end_est > f_start_est * 1.05, f"未识别出焦距递增变焦趋势：{f_start_est} -> {f_end_est}"

        # 将 2 个稳定轨迹绑定到 3D 锚点（使用当前中挡三角化的 3D 位置同步到场景锚点空物体模拟已对齐 3D 场景）
        long_tids = sorted(
            [tid for tid, tr in session.tracks.items() if tr.active_length() >= 18 and tid in sr_med.points_3d],
            key=lambda tid: -session.tracks[tid].active_length(),
        )
        assert len(long_tids) >= 5, "长轨迹数量不足以绑定测试锚点与锁定点"
        for i_a in range(4):
            tid_a = long_tids[i_a]
            anchor_objs[i_a].location = tuple(float(v) for v in sr_med.points_3d[tid_a])
            props.new_anchor_obj = anchor_objs[i_a].name
            props.new_anchor_track_id = tid_a
            assert "FINISHED" in bpy.ops.cmr.manage_anchor(action="ADD")
        bpy.context.view_layer.update()

        # 锁定第 5 条轨迹（Pin）验证任何切挡均保留
        pinned_tid = long_tids[4]
        assert "FINISHED" in bpy.ops.cmr.toggle_track_lock(track_id=pinned_tid)
        assert session.tracks[pinned_tid].is_locked

        # 点击「设为对齐基准」
        assert "FINISHED" in bpy.ops.cmr.set_alignment_reference()
        assert session.reference is not None
        print("  OK: 基准快照与 4 个 3D 锚点 + 1 个锁定点(Pin)已固化")

        print("=== [7/8] 测试三挡插针密度往返切换（中 -> 低 -> 高 -> 中）与对齐容差 + 超差回退 ===")
        # 7a) 中 -> 低（质量评分减点）
        assert "FINISHED" in bpy.ops.cmr.switch_density_tier(target_tier="LOW")
        ar_low = session.last_alignment
        sr_low = session.preview_solve
        low_ids_before_up = set(session.tracks.keys())
        print(
            f"  [中->低] 点数={sr_low.active_track_count}, 均误差={sr_low.mean_reproj_error_px:.2f}px, "
            f"最大位姿偏差={ar_low.max_pos_err_mm:.2f}mm / {ar_low.max_rot_err_deg:.3f}°, "
            f"锚点误差={ar_low.anchor_reproj_err_px:.2f}px, 焦距偏差={ar_low.max_focal_err_pct:.2f}%, 回退={ar_low.rolled_back}"
        )
        assert pinned_tid in session.tracks, "减点时误删了锁定点(Pin)！"
        for i_a in range(4):
            assert long_tids[i_a] in session.tracks, "减点时误删了 3D 锚点轨迹！"
        assert ar_low.within_tolerance and not ar_low.rolled_back, f"低挡切换超出对齐容差：{ar_low.message}"

        # 7b) 低 -> 高（增量补点：必须 100% 保留原有轨迹 ID）
        assert "FINISHED" in bpy.ops.cmr.switch_density_tier(target_tier="HIGH")
        ar_high = session.last_alignment
        sr_high = session.preview_solve
        high_ids = set(session.tracks.keys())
        assert low_ids_before_up.issubset(high_ids), "增点时未保留全部已有轨迹 ID！"
        print(
            f"  [低->高] 点数={sr_high.active_track_count}, 均误差={sr_high.mean_reproj_error_px:.2f}px, "
            f"最大位姿偏差={ar_high.max_pos_err_mm:.2f}mm / {ar_high.max_rot_err_deg:.3f}°, "
            f"锚点误差={ar_high.anchor_reproj_err_px:.2f}px, 焦距偏差={ar_high.max_focal_err_pct:.2f}%, 回退={ar_high.rolled_back}"
        )
        assert sr_high.active_track_count > sr_low.active_track_count, "低->高增点后有效点数未增加！"
        assert ar_high.within_tolerance and not ar_high.rolled_back, f"高挡切换超出对齐容差：{ar_high.message}"

        # 7c) 高 -> 中
        assert "FINISHED" in bpy.ops.cmr.switch_density_tier(target_tier="MEDIUM")
        ar_mid2 = session.last_alignment
        assert pinned_tid in session.tracks
        assert ar_mid2.within_tolerance and not ar_mid2.rolled_back, f"高->中超出容差：{ar_mid2.message}"
        print(
            f"  [高->中] 点数={session.preview_solve.active_track_count}, "
            f"最大位姿偏差={ar_mid2.max_pos_err_mm:.2f}mm / {ar_mid2.max_rot_err_deg:.3f}°"
        )

        # 7d) 超差自动回退专项测试：构造 80mm 局部损坏位姿，确认自动告警并回退至基准解
        corrupted = session.preview_solve
        corrupted.poses[12].location = corrupted.poses[12].location + np.array([0.08, 0.0, 0.0])
        rb_solve, rb_rep = align_solve_to_reference(
            corrupted, session.reference, session.tracks, session.reference.anchors,
            tol_pos_mm=2.0, tol_rot_deg=0.2, tol_anchor_px=1.0, tol_focal_pct=1.0,
            auto_rollback=True, refine_with_anchors=False,
        )
        assert not rb_rep.within_tolerance and rb_rep.rolled_back, "超差保护未能触发自动回退！"
        err_after_rb = float(np.linalg.norm(rb_solve.poses[12].location - session.reference.poses[12].location) * 1000.0)
        assert err_after_rb < 1e-4, f"回退后位姿未恢复基准：{err_after_rb} mm"
        print(f"  OK: 超差自动回退校验通过（{rb_rep.message}）")

        print("=== [8/8] 测试平滑、关键帧抽稀、应用结果、Clip 同步、导出与只读完整性 ===")
        props.smooth_pose_strength = 0.25
        props.smooth_focal_strength = 0.25
        assert "FINISHED" in bpy.ops.cmr.smooth_trajectory()

        props.enable_sparsify = True
        props.sparse_pos_mm = 2.0
        props.sparse_rot_deg = 0.15
        props.sparse_focal_mm = 0.25
        assert "FINISHED" in bpy.ops.cmr.preview_decision(action="APPLY")

        target_cam = bpy.data.objects.get(TARGET_CAMERA_NAME)
        assert target_cam is not None and scene.camera == target_cam
        obj_fcs = _iter_id_fcurves(target_cam)
        cam_fcs = _iter_id_fcurves(target_cam.data)
        assert any(fc.data_path == "location" for fc in obj_fcs), "缺少 location F-Curve"
        assert any(fc.data_path == "rotation_euler" for fc in obj_fcs), "缺少 rotation_euler F-Curve"
        assert any(fc.data_path == "lens" for fc in cam_fcs), "缺少 lens 变焦 F-Curve"
        kf_count = len(cam_fcs[0].keyframe_points)
        print(f"  OK: RecoveredCamera 关键帧写入成功（Blender 5.3 Slotted Action，抽稀后 {kf_count}/24 关键帧）")

        assert "FINISHED" in bpy.ops.cmr.sync_clip_editor()

        traj_json = os.path.join(td, "traj.json")
        props.export_traj_path = traj_json
        assert "FINISHED" in bpy.ops.cmr.export_trajectory()
        assert os.path.isfile(traj_json)

        focal_csv = os.path.join(td, "focal.csv")
        props.focal_csv_path = focal_csv
        assert "FINISHED" in bpy.ops.cmr.focal_curve_csv(action="EXPORT")
        assert "FINISHED" in bpy.ops.cmr.focal_curve_csv(action="IMPORT")

        # 验证用户原视频 SHA-256 与用户建筑变换 100% 未被改动
        sha_after = _sha256(mp4_path)
        assert sha_before == sha_after, "原视频文件被修改！"
        building_mat_after = to_f64_contiguous(user_building.matrix_world)
        assert np.allclose(building_mat_before, building_mat_after, atol=1e-6), "用户既有3D场景物体被修改！"
        print("  OK: 源视频 SHA-256 与用户既有 3D 场景物体均 100% 只读无损")
      finally:
        # 释放 MovieClip 文件句柄，避免 Windows 删除临时目录时报 WinError 32
        for clip in list(bpy.data.movieclips):
            bpy.data.movieclips.remove(clip)

    cmr.unregister()
    print("\nALL BLENDER 5.3 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
