# -*- coding: utf-8 -*-
"""依赖自检、数据结构、坐标约定常量与场景运行时状态管理。

Blender 5.3 / Python 3.13 兼容说明：
- Blender 5.1+ 默认不再自动加载用户 site-packages；仅在用户明确勾选确认后，
  才会将用户目录加入 sys.path。
- 所有可选第三方库（cv2 / scipy / ultralytics / onnxruntime）导入均做安全兜底，
  缺失时自动降级为 bpy + numpy + 标准库实现，绝不引发启动崩溃。
- mathutils 矩阵/向量转 NumPy 统一使用 np.ascontiguousarray(..., dtype=np.float64)，
  规避 Blender 5.0+ float32 非连续内存视图问题。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import os
import shutil
import site
import sys
from typing import Dict, List, Optional, Tuple
import numpy as np

# ---------------------------------------------------------------------------
# 坐标约定常量（OpenCV 相机系 <-> Blender 相机系）
# ---------------------------------------------------------------------------
# OpenCV 相机坐标系：+X 向右，+Y 向下，+Z 向前（沿视线方向）。
# Blender 相机坐标系：+X 向右，+Y 向上，-Z 向前（镜头朝向 -Z）。
# 从 OpenCV 相机坐标变换到 Blender 相机坐标的正交旋转矩阵：
#     P_cam_bl = R_CV_TO_BL @ P_cam_cv
#     其中 R_CV_TO_BL = diag(1, -1, -1)，满足 R^T = R 且 det(R) = +1（纯旋转，绕 X 轴旋转 180°）。
# 若 OpenCV 世界系到相机系外参为 X_cam_cv = R_cw @ X_world + t_cw，
# 则相机在世界系中的位姿（Camera-to-World，Blender 相机局部轴朝向）为：
#     R_wc_bl = R_cw^T @ R_CV_TO_BL^T = R_cw^T @ R_CV_TO_BL
#     C_world = -R_cw^T @ t_cw
R_CV_TO_BL: np.ndarray = np.ascontiguousarray(
    np.diag([1.0, -1.0, -1.0]), dtype=np.float64
)


def to_f64_contiguous(arr) -> np.ndarray:
    """将 mathutils 对象或任意数组安全转为 float64 C 连续 NumPy 数组。"""
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float64), dtype=np.float64)


# ---------------------------------------------------------------------------
# 依赖自检与用户确认后加载 site-packages
# ---------------------------------------------------------------------------

@dataclass
class DependencyStatus:
    """第三方可选依赖检测结果。"""
    has_cv2: bool = False
    has_scipy: bool = False
    has_ultralytics: bool = False
    has_onnxruntime: bool = False
    has_ffmpeg: bool = False
    has_colmap: bool = False
    user_site_path: str = ""
    user_site_loaded: bool = False

    def summary_zh(self) -> str:
        """生成面向 UI 的中文依赖摘要。"""
        items = [
            f"OpenCV: {'已就绪' if self.has_cv2 else '未安装(已降级纯NumPy)'}",
            f"SciPy: {'已就绪' if self.has_scipy else '未安装(已降级纯NumPy)'}",
            f"YOLO/ONNX: {'已就绪' if (self.has_ultralytics or self.has_onnxruntime) else '未安装(已降级运动残差遮罩)'}",
            f"FFmpeg: {'已就绪' if self.has_ffmpeg else '未检测到(已降级Blender内置解码)'}",
        ]
        return " | ".join(items)


def get_user_site_packages_path() -> str:
    """获取当前 Python 3.13 对应的用户 site-packages 目录路径。"""
    try:
        return site.getusersitepackages()
    except Exception:
        ver = f"Python{sys.version_info.major}{sys.version_info.minor}"
        return os.path.join(
            os.environ.get("APPDATA", ""), "Python", ver, "site-packages"
        )


def apply_user_site_policy(allow_user_site: bool, extra_site_path: str = "") -> Tuple[bool, str]:
    """仅在用户明确授权后将外部 site-packages 路径加入 sys.path。"""
    added_paths: List[str] = []
    if not allow_user_site:
        return False, "未启用用户 site-packages（严格遵循 Blender 5.1+ 默认隔离策略）"

    candidates = [get_user_site_packages_path()]
    if extra_site_path and os.path.isdir(extra_site_path):
        candidates.append(extra_site_path)

    for path in candidates:
        if path and os.path.isdir(path) and path not in sys.path:
            sys.path.append(path)
            added_paths.append(path)

    importlib.invalidate_caches()
    if added_paths:
        return True, f"已按用户授权加入路径: {', '.join(added_paths)}"
    return True, "用户 site-packages 路径已在 sys.path 中或目录不存在"


def _try_import(module_name: str):
    """安全尝试导入可选模块，失败返回 None 而不抛异常。"""
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def check_dependencies(allow_user_site: bool = False, extra_site_path: str = "") -> DependencyStatus:
    """执行完整依赖自检，确保任何缺失均优雅降级。"""
    loaded = False
    if allow_user_site:
        loaded, _ = apply_user_site_policy(True, extra_site_path)

    status = DependencyStatus(
        has_cv2=_try_import("cv2") is not None,
        has_scipy=_try_import("scipy") is not None,
        has_ultralytics=_try_import("ultralytics") is not None,
        has_onnxruntime=_try_import("onnxruntime") is not None,
        has_ffmpeg=shutil.which("ffmpeg") is not None,
        has_colmap=shutil.which("colmap") is not None,
        user_site_path=get_user_site_packages_path(),
        user_site_loaded=loaded,
    )
    return status


def get_install_guide_zh() -> str:
    """返回针对 Blender 5.3 内置 Python 3.13 的依赖安装指引。"""
    py_exe = sys.executable
    return (
        "可选加速依赖安装指引（不安装也可完整运行内置纯 NumPy 方案）：\n"
        f"1. 使用 Blender 5.3 内置 Python 安装（推荐）：\n"
        f'   "{py_exe}" -m pip install opencv-python scipy\n'
        "2. 如需人物/物体实例分割增强遮罩，可再安装：\n"
        f'   "{py_exe}" -m pip install ultralytics onnxruntime\n'
        "3. 若安装在系统用户目录，请在插件偏好设置中勾选「允许加载用户 site-packages」。"
    )


# ---------------------------------------------------------------------------
# 核心数据结构
# ---------------------------------------------------------------------------

@dataclass
class VideoMeta:
    """只读视频元信息（不修改原视频文件）。"""
    filepath: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    frame_start: int = 1
    frame_end: int = 1
    frame_step: int = 1
    container_metadata: Dict[str, str] = field(default_factory=dict)
    exif_focal_mm: Optional[float] = None
    exif_focal_35mm: Optional[float] = None
    exif_sensor_width_mm: Optional[float] = None
    decoder_backend: str = "bpy_vse"


@dataclass
class TrackObservation:
    """单帧上的 2D 特征观测点（像素坐标，左上角为原点 +X右 +Y下）。"""
    frame: int
    x: float
    y: float
    response: float = 0.0
    masked_out: bool = False


@dataclass
class Track2D:
    """跨帧特征点轨迹，支持锁定（Pin）与 3D 锚点绑定。"""
    track_id: int
    observations: Dict[int, TrackObservation] = field(default_factory=dict)
    is_locked: bool = False
    is_anchor: bool = False
    anchor_object_name: str = ""
    reproj_error_px: float = 0.0
    parallax_px: float = 0.0
    point_3d: Optional[np.ndarray] = None  # shape (3,) float64

    def active_frames(self) -> List[int]:
        """返回未被遮罩剔除的有效帧号（升序）。"""
        return sorted(
            f for f, obs in self.observations.items() if not obs.masked_out
        )

    def active_length(self) -> int:
        return sum(1 for obs in self.observations.values() if not obs.masked_out)


@dataclass
class DynamicMaskResult:
    """每帧与视频同分辨率、同帧号的动态物体二值遮罩结果。"""
    width: int
    height: int
    mode: str  # 'MOVING_DYNAMIC' | 'ALL_DYNAMIC_CLASS' | 'OFF'
    backend_used: str  # 'optical_flow_ransac' | 'yolo_motion' | 'onnx_motion' | 'disabled'
    auto_masks: Dict[int, np.ndarray] = field(default_factory=dict)     # uint8 {0,1}
    manual_add: Dict[int, np.ndarray] = field(default_factory=dict)     # uint8 {0,1}
    manual_erase: Dict[int, np.ndarray] = field(default_factory=dict)   # uint8 {0,1}
    feather_maps: Dict[int, np.ndarray] = field(default_factory=dict)   # float32 [0,1]
    coverage_ratio: float = 0.0
    excluded_track_count: int = 0
    warning_msg: str = ""

    def effective_mask(self, frame: int) -> np.ndarray:
        """合成生效遮罩：(auto | manual_add) & (~manual_erase)，保留手动修补。"""
        base = self.auto_masks.get(frame)
        if base is None:
            eff = np.zeros((self.height, self.width), dtype=np.uint8)
        else:
            eff = base.copy()
        add = self.manual_add.get(frame)
        if add is not None and add.shape == eff.shape:
            eff = np.bitwise_or(eff, add)
        erase = self.manual_erase.get(frame)
        if erase is not None and erase.shape == eff.shape:
            eff = np.bitwise_and(eff, (erase == 0).astype(np.uint8))
        return eff


@dataclass
class FocalEstimate:
    """焦距识别与逐帧变焦曲线结果。"""
    frames: List[int]
    focal_mm: Dict[int, float]           # 逐帧焦距（mm，对应 sensor_width_mm）
    sensor_width_mm: float = 36.0
    image_width_px: int = 1920
    image_height_px: int = 1080
    principal_point_px: Tuple[float, float] = (960.0, 540.0)
    k1: float = 0.0
    k2: float = 0.0
    source: str = "FALLBACK_35MM"        # 'EXIF_META' | 'SELF_CALIB' | 'LOCKED_REF' | 'MANUAL' | 'FALLBACK_35MM'
    confidence: float = 0.0              # [0, 1]
    has_zoom: bool = False
    zoom_start_frame: int = 0
    zoom_end_frame: int = 0
    zoom_amplitude_pct: float = 0.0
    dolly_zoom_ambiguous: bool = False
    warning_msg: str = ""

    def focal_px(self, frame: int) -> float:
        """按标准换算公式 f_px = (f_mm / sensor_width_mm) * image_width_px 返回像素焦距。"""
        f_mm = self.focal_mm.get(frame, next(iter(self.focal_mm.values()), 35.0))
        return float((f_mm / max(self.sensor_width_mm, 1e-6)) * self.image_width_px)

    def fov_h_deg(self, frame: int) -> float:
        """水平视角 FOV_H(°) = 2 * atan(sensor_width / (2 * f_mm)) * 180 / pi。"""
        f_mm = self.focal_mm.get(frame, next(iter(self.focal_mm.values()), 35.0))
        return float(2.0 * np.degrees(np.arctan2(self.sensor_width_mm, 2.0 * max(f_mm, 1e-6))))

    def focal_35mm_eq(self, frame: int) -> float:
        """35mm 全画幅等效焦距。"""
        f_mm = self.focal_mm.get(frame, next(iter(self.focal_mm.values()), 35.0))
        return float(f_mm * (36.0 / max(self.sensor_width_mm, 1e-6)))


@dataclass
class CameraFramePose:
    """单帧相机位姿（统一存储 Blender 世界坐标系下的 Camera-to-World）。"""
    frame: int
    location: np.ndarray        # shape (3,) float64，单位：米
    rotation_mat: np.ndarray    # shape (3, 3) float64，Blender 相机局部轴 -> 世界系
    focal_mm: float
    reproj_error_px: float = 0.0

    def copy(self) -> "CameraFramePose":
        return CameraFramePose(
            frame=self.frame,
            location=to_f64_contiguous(self.location).copy(),
            rotation_mat=to_f64_contiguous(self.rotation_mat).copy(),
            focal_mm=float(self.focal_mm),
            reproj_error_px=float(self.reproj_error_px),
        )


@dataclass
class AnchorConstraint:
    """用户指定的 3D 场景锚点与 2D 追踪点强约束对应。"""
    anchor_id: str
    object_name: str
    track_id: int
    world_position: np.ndarray  # shape (3,) float64
    weight: float = 25.0


@dataclass
class SolveResult:
    """一次完整相机求解结果（用于预览隔离、比对与应用）。"""
    density_tier: str  # 'LOW' | 'MEDIUM' | 'HIGH'
    poses: Dict[int, CameraFramePose]
    points_3d: Dict[int, np.ndarray]  # track_id -> (3,) float64 in Blender world
    focal_estimate: FocalEstimate
    mean_reproj_error_px: float
    max_reproj_error_px: float
    active_track_count: int
    masked_track_count: int
    solver_backend: str = "INTERNAL"
    degeneracy_warnings: List[str] = field(default_factory=list)


@dataclass
class ReferenceSnapshot:
    """对齐基准快照（用于跨挡位/遮罩/焦距切换时的 Sim(3) 配准与回退）。"""
    poses: Dict[int, CameraFramePose]
    points_3d: Dict[int, np.ndarray]
    focal_estimate: FocalEstimate
    frame_start: int
    frame_end: int
    frame_step: int
    anchors: List[AnchorConstraint] = field(default_factory=list)
    density_tier: str = "MEDIUM"


@dataclass
class AlignmentReport:
    """新解与对齐基准之间的偏差评估与容差判定报告。"""
    aligned: bool = False
    within_tolerance: bool = True
    rolled_back: bool = False
    sim3_scale: float = 1.0
    sim3_rotation: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    sim3_translation: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    mean_pos_err_mm: float = 0.0
    max_pos_err_mm: float = 0.0
    mean_rot_err_deg: float = 0.0
    max_rot_err_deg: float = 0.0
    anchor_reproj_err_px: float = 0.0
    max_focal_err_pct: float = 0.0
    message: str = ""


@dataclass
class SessionState:
    """绑定到单个 Blender Scene 的内存会话状态（避免污染 Scene ID 属性字典）。"""
    video_meta: Optional[VideoMeta] = None
    frames_gray: Dict[int, np.ndarray] = field(default_factory=dict)  # uint8 (H, W)
    frames_rgb: Dict[int, np.ndarray] = field(default_factory=dict)   # uint8 (H, W, 3)
    mask_result: Optional[DynamicMaskResult] = None
    tracks: Dict[int, Track2D] = field(default_factory=dict)
    next_track_id: int = 1
    current_density: str = "MEDIUM"
    focal_estimate: Optional[FocalEstimate] = None
    preview_solve: Optional[SolveResult] = None
    applied_solve: Optional[SolveResult] = None
    reference: Optional[ReferenceSnapshot] = None
    last_alignment: Optional[AlignmentReport] = None
    dep_status: Optional[DependencyStatus] = None
    pending_mask_anchor_ids: List[str] = field(default_factory=list)


# 场景会话缓存：以 Scene.as_pointer() 为键，不依赖 bpy.data.all_ids 顺序
_SCENE_SESSIONS: Dict[int, SessionState] = {}


def get_session(scene) -> SessionState:
    """获取或初始化当前场景对应的会话状态。"""
    key = scene.as_pointer() if hasattr(scene, "as_pointer") else id(scene)
    if key not in _SCENE_SESSIONS:
        _SCENE_SESSIONS[key] = SessionState()
    return _SCENE_SESSIONS[key]


def clear_all_sessions() -> None:
    """插件卸载时清理内存会话。"""
    _SCENE_SESSIONS.clear()
