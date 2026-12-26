# Blender 5.3 视频相机运镜自动还原插件 (`camera_motion_recovery`)

输入一段视频，自动还原拍摄时的相机运镜并在 Blender 5.3 场景中生成带逐帧位姿与焦距（含连续变焦）关键帧的动画相机 `RecoveredCamera`。

## 核心特性

1. **三挡插针密度无漂移切换（低 30 / 中 80 / 高 180）**
   - 主界面仅暴露「低 / 中 / 高」三挡单选，目标点数在高级设置中可微调；
   - **低 $\to$ 中/高（增点）**：完整保留已有轨迹 ID、历史观测、锁定点（Pin）与 3D 锚点，仅在非遮罩覆盖不足区增量补点；
   - **高 $\to$ 中/低（减点）**：按轨迹长度、视差、重投影误差与空间分布均匀度综合评分 + 全帧时序保底分层剔除，锁定点与锚点永不删除；
   - **对齐保持机制**：通过对齐基准快照、3D 锚点强约束、加权 **Umeyama Sim(3)** 配准与容差校验（默认位置 $\le 2\text{ mm}$、旋转 $\le 0.2^\circ$、锚点 $\le 1\text{ px}$、焦距 $\le 1\%$），超差自动告警并回退基准解；结果默认写入预览相机 `RecoveredCamera_Preview` 隔离。

2. **动态物体自动遮罩（人物等运动前景）**
   - 零外部模型依赖默认路径：3 层金字塔光流 + 亮度归一化帧差 + RANSAC 基础矩阵 $F$/单应矩阵 $H$ 双模型几何残差 + 形态学闭运算/最小面积过滤/膨胀与羽化；
   - 可选语义增强路径：配置 YOLO 模型路径后自动启用「语义类别 + 运动一致性」双重判定；
   - 支持红色半透明叠显、画笔增加/擦除手动修补（切挡与重算自动遮罩时默认保留）以及 PNG 遮罩序列导出/导入。

3. **自动识别视频焦距与连续变焦 $f(t)$**
   - 按「容器/EXIF 元数据 $\to$ 变焦补偿本质矩阵自标定 + 正则化平滑变焦曲线 $\to$ 35mm 等效焦距安全回退（附置信度与告警）」三级优先级自动识别；
   - 内置推拉（Dolly）与变焦（Zoom）歧义检测，支持在「允许变焦 / 锁定单一焦距」间切换、CSV 导入导出与切挡基准焦距锁定。

4. **Blender 5.3（Python 3.13）原生兼容与零强制依赖**
   - 仅依赖 `bpy` + Blender 内置 `numpy` + 标准库即可运行；可选 `opencv-python` / `scipy` / `ultralytics` 均具备自检与优雅降级，并严格遵循 Blender 5.1+ 用户 `site-packages` 隔离规范；
   - 兼容 Blender 5.3 Slotted Actions、`mathutils` `float32` 连续转换、只读 `PropertyGroup` 属性与后台批处理模式（`blender -b --python ...`）；
   - 全程严格只读源视频，绝不转码、不裁切、不改动原视频或场景既有物体。

## 安装方式

### 方式一：传统插件安装（推荐，支持 `bl_info`）
1. 从本仓库 **Releases** 下载 `camera_motion_recovery.zip`（或将本仓库 `camera_motion_recovery/` 文件夹打包为 ZIP）；
2. 打开 Blender 5.3 $\to$ `编辑 > 偏好设置 > 插件` $\to$ 右上角菜单 **从磁盘安装**，选择 ZIP 并启用；
3. 在 3D 视图按 `N` 键，切换至右侧 **「运镜还原」** 面板。

### 方式二：迁移为 Blender 5.3 Extension
参考 [blender_manifest.toml.example](blender_manifest.toml.example)，将其复制到 `camera_motion_recovery/blender_manifest.toml` 并移除 `camera_motion_recovery/__init__.py` 中的 `bl_info` 即可。

## 自动化验证（Blender 5.3 后台模式）

```powershell
& "D:\Program Files\blender.exe" -b --python tests/verify_blender53.py
```

## 目录结构

```text
camera_motion_recovery/
├── __init__.py            # 插件入口（bl_info + 后台批处理 API）
├── deps_and_state.py      # 依赖自检、sys.path 策略、坐标约定与会话数据结构
├── video_io.py            # 只读视频元信息/EXIF 解析与三级帧解码
├── dynamic_mask.py        # 光流+RANSAC 动态遮罩、可选语义增强与画笔修补
├── feature_tracking.py    # Shi-Tomasi 检测、双向金字塔 KLT 追踪与增量补点
├── track_density.py       # 低/中/高三挡密度切换与综合评分减点
├── focal_estimation.py    # 三级焦距识别、变焦平滑正则与推拉歧义检测
├── camera_solve.py        # 两视图初始化、三角化、PnP 与联合 Bundle Adjustment
├── anchor_alignment.py    # 对齐基准快照、Sim(3) 配准与超差自动回退
├── smoothing.py           # SO(3) 测地平滑、焦距平滑与 RDP 关键帧抽稀
├── blender_bridge.py      # Blender 5.3 Slotted Action 写入、预览隔离、Clip 同步与导出
└── ui.py                  # 3D 视图 N 面板（运镜还原）与可撤销 Operators
tests/
└── verify_blender53.py    # Blender 5.3 实机端到端自动化验收脚本
blender_manifest.toml.example
```
