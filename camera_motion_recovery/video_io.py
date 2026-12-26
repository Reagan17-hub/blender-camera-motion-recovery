# -*- coding: utf-8 -*-
"""视频只读导入、元信息/EXIF解析与多级降级帧解码模块。

硬性约束：
1. 整个生命周期内对源视频文件严格只读，绝不转码、不裁切、不改动原视频帧率、
   分辨率或时间轴映射关系。
2. 三级解码降级策略（全部支持后台模式 blender -b）：
   - 优先路径 1：OpenCV (cv2.VideoCapture)，随机寻帧快（可选依赖）；
   - 优先路径 2：系统 FFmpeg 子进程只读管道（零 Python 依赖，速度快）；
   - 保底路径 3：纯 bpy 隔离临时场景 VSE 帧解码（零外部工具、零第三方库），
     并规避 Blender 5.3 废弃的 sequencer.update_scene_frame_range 与旧 strips 属性。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from .deps_and_state import VideoMeta, _try_import

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def _parse_focal_from_metadata_dict(meta: Dict[str, str]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """从容器元数据键值中提取焦距(mm)、35mm等效焦距与传感器宽度(mm)。"""
    focal_mm: Optional[float] = None
    focal_35: Optional[float] = None
    sensor_w: Optional[float] = None
    if not meta:
        return focal_mm, focal_35, sensor_w

    num_pat = re.compile(r"([0-9]+(?:\.[0-9]+)?)")
    for raw_k, raw_v in meta.items():
        k = str(raw_k).lower()
        v = str(raw_v)
        m = num_pat.search(v)
        if not m:
            continue
        val = float(m.group(1))
        if val <= 0.1 or val > 2000.0:
            continue
        if "35mm" in k and "focal" in k:
            focal_35 = val
        elif "focal" in k and ("length" in k or "len" in k or k.endswith("focal")):
            if focal_mm is None:
                focal_mm = val
        elif "sensor" in k and "width" in k:
            sensor_w = val
    return focal_mm, focal_35, sensor_w


def _scan_binary_exif_focal(filepath: str, max_bytes: int = 2_000_000) -> Tuple[Optional[float], Optional[float]]:
    """只读扫描 MP4/MOV 头尾原子中的常见 XMP/QuickTime 焦距文本标签。"""
    focal_mm: Optional[float] = None
    focal_35: Optional[float] = None
    try:
        size = os.path.getsize(filepath)
        chunks: List[bytes] = []
        with open(filepath, "rb") as f:
            chunks.append(f.read(min(size, max_bytes // 2)))
            if size > max_bytes // 2:
                f.seek(max(0, size - max_bytes // 2))
                chunks.append(f.read(max_bytes // 2))
        blob = b"".join(chunks).decode("latin-1", errors="ignore")

        m35 = re.search(
            r"(?:FocalLengthIn35mm(?:Film|Format)[^0-9]{0,16}|focal_length_35mm[^0-9]{0,16})([0-9]+(?:\.[0-9]+)?)",
            blob,
            re.IGNORECASE,
        )
        if m35:
            val = float(m35.group(1))
            if 6.0 <= val <= 1200.0:
                focal_35 = val

        mf = re.search(
            r"(?:exif:FocalLength[^>0-9]{0,16}|camera\.focal_length[^0-9]{0,16})([0-9]+(?:\.[0-9]+)?)(?:/([0-9]+(?:\.[0-9]+)?))?",
            blob,
            re.IGNORECASE,
        )
        if mf:
            num = float(mf.group(1))
            den = float(mf.group(2)) if mf.group(2) else 1.0
            val = num / max(den, 1e-6)
            if 1.0 <= val <= 1200.0:
                focal_mm = val
    except Exception:
        pass
    return focal_mm, focal_35


def read_video_metadata(filepath: str, prefer_cv2: bool = True) -> VideoMeta:
    """只读读取视频分辨率、帧率、总帧数、时长及容器/EXIF 焦距元数据。"""
    abs_path = os.path.abspath(filepath)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"视频文件不存在：{abs_path}")

    ext = os.path.splitext(abs_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"不支持的视频格式 '{ext}'，请使用 MP4 / MOV / AVI 文件。")

    width = height = total_frames = 0
    fps = 24.0
    container_meta: Dict[str, str] = {}
    decoder_backend = "bpy_vse"

    # 1) 优先使用 Blender 原生 MovieClip 只读解析（零第三方依赖、直接获取容器元数据）
    bpy = _try_import("bpy")
    if bpy is not None and hasattr(bpy.data, "movieclips"):
        clip = None
        existing = False
        for c in bpy.data.movieclips:
            if os.path.abspath(bpy.path.abspath(c.filepath)) == abs_path:
                clip = c
                existing = True
                break
        if clip is None:
            clip = bpy.data.movieclips.load(abs_path, check_existing=True)
        try:
            width = int(clip.size[0])
            height = int(clip.size[1])
            total_frames = int(clip.frame_duration)
            fps = float(clip.fps) if float(clip.fps) > 0 else 24.0
            if hasattr(clip, "metadata"):
                raw_meta = clip.metadata()
                if raw_meta:
                    container_meta = {str(k): str(v) for k, v in raw_meta.items()}
        finally:
            if clip is not None and not existing and clip.users == 0:
                bpy.data.movieclips.remove(clip)

    # 2) 若需要补齐或选择加速后端，检测 cv2 / ffmpeg
    cv2 = _try_import("cv2") if prefer_cv2 else None
    if cv2 is not None:
        cap = cv2.VideoCapture(abs_path)
        if cap.isOpened():
            if width <= 0:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            if height <= 0:
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if total_frames <= 0:
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap_fps = float(cap.get(cv2.CAP_PROP_FPS))
            if fps <= 0 and cap_fps > 0:
                fps = cap_fps
            decoder_backend = "cv2"
        cap.release()
    elif shutil.which("ffmpeg") is not None:
        decoder_backend = "ffmpeg_pipe"

    if width <= 0 or height <= 0 or total_frames <= 0:
        raise RuntimeError(
            f"无法读取视频元信息（width={width}, height={height}, frames={total_frames}），请检查视频编码是否完整。"
        )

    focal_mm, focal_35, sensor_w = _parse_focal_from_metadata_dict(container_meta)
    if focal_mm is None and focal_35 is None:
        b_focal, b_focal35 = _scan_binary_exif_focal(abs_path)
        focal_mm = focal_mm or b_focal
        focal_35 = focal_35 or b_focal35

    duration = float(total_frames) / max(fps, 1e-6)
    return VideoMeta(
        filepath=abs_path,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_sec=duration,
        frame_start=1,
        frame_end=total_frames,
        frame_step=1,
        container_metadata=container_meta,
        exif_focal_mm=focal_mm,
        exif_focal_35mm=focal_35,
        exif_sensor_width_mm=sensor_w,
        decoder_backend=decoder_backend,
    )


def _rgb_to_gray_u8(rgb: np.ndarray) -> np.ndarray:
    """BT.601 灰度转换，输出连续 uint8 (H, W)。"""
    gray = (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    )
    return np.ascontiguousarray(np.clip(gray, 0.0, 255.0).astype(np.uint8))


def _decode_frames_cv2(
    meta: VideoMeta,
    frame_indices: List[int],
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Dict[int, np.ndarray]:
    """通过 OpenCV 只读解码指定 1-indexed 帧号为 RGB uint8 图像。"""
    cv2 = _try_import("cv2")
    if cv2 is None:
        raise RuntimeError("OpenCV 未安装")
    cap = cv2.VideoCapture(meta.filepath)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV 无法打开视频：{meta.filepath}")
    frames_rgb: Dict[int, np.ndarray] = {}
    wanted = set(frame_indices)
    max_f = max(frame_indices)
    idx = 0
    try:
        while idx < max_f:
            ok, bgr = cap.read()
            if not ok:
                break
            idx += 1  # 1-indexed 与 Blender 时间轴帧号严格一致
            if idx in wanted:
                rgb = np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)
                frames_rgb[idx] = rgb
                if progress_cb:
                    progress_cb(len(frames_rgb) / max(len(wanted), 1))
    finally:
        cap.release()
    return frames_rgb


def _decode_frames_ffmpeg(
    meta: VideoMeta,
    frame_indices: List[int],
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Dict[int, np.ndarray]:
    """通过 FFmpeg 只读标准输出管道解码帧，不落盘、不修改原视频。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未检测到 ffmpeg 可执行文件")
    w, h = meta.width, meta.height
    frame_bytes = w * h * 3
    wanted = set(frame_indices)
    max_f = max(frame_indices)

    cmd = [
        ffmpeg, "-v", "error", "-nostdin",
        "-i", meta.filepath,
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-vsync", "0", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frames_rgb: Dict[int, np.ndarray] = {}
    idx = 0
    try:
        assert proc.stdout is not None
        while idx < max_f:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            idx += 1
            if idx in wanted:
                arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
                frames_rgb[idx] = np.ascontiguousarray(arr, dtype=np.uint8)
                if progress_cb:
                    progress_cb(len(frames_rgb) / max(len(wanted), 1))
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            pass
    return frames_rgb


def _decode_frames_bpy_vse(
    meta: VideoMeta,
    frame_start: int,
    frame_end: int,
    frame_step: int,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Dict[int, np.ndarray]:
    """纯 bpy 隔离临时场景 VSE 解码（零外部依赖，兼容 Blender 5.3 与后台模式）。

    注意事项（Blender 5.3）：
    - 使用 sequence_editor.strips（兼容回退 sequences），绝不调用已废弃的
      sequencer.update_scene_frame_range；
    - 临时场景完全隔离，解码完毕立即清理，绝不影响用户原场景和原视频。
    """
    import bpy

    w, h = meta.width, meta.height
    tmp_sc = bpy.data.scenes.new("__cmr_tmp_video_decode")
    frames_rgb: Dict[int, np.ndarray] = {}
    try:
        tmp_sc.render.resolution_x = w
        tmp_sc.render.resolution_y = h
        tmp_sc.render.resolution_percentage = 100
        tmp_sc.render.use_sequencer = True
        tmp_sc.render.use_compositing = False
        if hasattr(tmp_sc, "view_settings"):
            try:
                tmp_sc.view_settings.view_transform = "Standard"
            except Exception:
                pass
        tmp_sc.render.image_settings.file_format = "BMP"
        tmp_sc.render.image_settings.color_mode = "RGB"
        tmp_sc.sequence_editor_create()
        se = tmp_sc.sequence_editor
        strips_col = se.strips if hasattr(se, "strips") else se.sequences
        strips_col.new_movie("__cmr_src", meta.filepath, 1, 1)

        tmp_sc.frame_start = int(frame_start)
        tmp_sc.frame_end = int(frame_end)
        tmp_sc.frame_step = max(1, int(frame_step))

        with tempfile.TemporaryDirectory(prefix="cmr_vse_") as td:
            tmp_sc.render.filepath = os.path.join(td, "frame_")
            bpy.ops.render.render(animation=True, scene=tmp_sc.name)

            expected = list(range(frame_start, frame_end + 1, max(1, frame_step)))
            for i, fno in enumerate(expected):
                bmp_path = os.path.join(td, f"frame_{fno:04d}.bmp")
                if not os.path.isfile(bmp_path):
                    continue
                im = bpy.data.images.load(bmp_path, check_existing=False)
                try:
                    ch = int(im.channels)
                    buf = np.empty(w * h * ch, dtype=np.float32)
                    im.pixels.foreach_get(buf)
                    # Blender 图像原点在左下角，垂直翻转至标准图像坐标系（左上角原点）
                    rgb_f = buf.reshape((h, w, ch))[::-1, :, :3]
                    frames_rgb[fno] = np.ascontiguousarray(
                        np.clip(rgb_f * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                    )
                finally:
                    bpy.data.images.remove(im)
                if progress_cb:
                    progress_cb((i + 1) / max(len(expected), 1))
    finally:
        if tmp_sc.name in bpy.data.scenes:
            bpy.data.scenes.remove(tmp_sc)
    return frames_rgb


def load_video_frames(
    meta: VideoMeta,
    frame_start: int,
    frame_end: int,
    frame_step: int = 1,
    prefer_cv2: bool = True,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], str]:
    """按起止帧与抽帧步长只读加载视频帧，返回 (frames_rgb, frames_gray, backend)。

    保证：返回的字典键与原视频 1-indexed 帧号严格一致，绝不改变时间轴对应关系。
    """
    f_start = max(1, min(int(frame_start), meta.total_frames))
    f_end = max(f_start, min(int(frame_end), meta.total_frames))
    step = max(1, int(frame_step))
    indices = list(range(f_start, f_end + 1, step))
    if len(indices) < 2:
        raise ValueError("有效采样帧数不足 2 帧，请调大起止帧范围或减小抽帧步长。")

    frames_rgb: Dict[int, np.ndarray] = {}
    used_backend = ""

    # 三级解码回退
    if prefer_cv2 and _try_import("cv2") is not None:
        try:
            frames_rgb = _decode_frames_cv2(meta, indices, progress_cb)
            used_backend = "cv2"
        except Exception:
            frames_rgb = {}

    if not frames_rgb and shutil.which("ffmpeg") is not None:
        try:
            frames_rgb = _decode_frames_ffmpeg(meta, indices, progress_cb)
            used_backend = "ffmpeg_pipe"
        except Exception:
            frames_rgb = {}

    if not frames_rgb:
        frames_rgb = _decode_frames_bpy_vse(meta, f_start, f_end, step, progress_cb)
        used_backend = "bpy_vse"

    if len(frames_rgb) < 2:
        raise RuntimeError("视频帧解码失败，未能获取足够帧数，请检查视频文件是否损坏。")

    frames_gray = {f: _rgb_to_gray_u8(rgb) for f, rgb in frames_rgb.items()}
    meta.frame_start = f_start
    meta.frame_end = f_end
    meta.frame_step = step
    meta.decoder_backend = used_backend
    return frames_rgb, frames_gray, used_backend
