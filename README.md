# EventCamera — 基于事件相机的交通场景目标检测与对比系统

> 毕业设计项目：围绕 **事件相机（Dynamic Vision Sensor, DVS）** 在极端光照（低光照、高曝光、雨天等）交通场景下的目标检测优势，构建“事件仿真 / 真实数据预处理 → 3 通道表征与 YOLOv8m 检测 → PyQt5 同屏实时对比演示 → 真值定量评测与基准测试”的完整闭环系统。

---

## 1. 核心特性

- **双路线事件数据供给**
  - **自研帧差事件模拟器**（`src/simulator.py`）：支持实时在线生成与训练对齐的 3 通道事件帧，以及离线 `.npz` 事件流导出。
  - **v2e 物理级开源模拟器集成**（`scripts/run_v2e.py`）：采用流式缓冲处理 GB 级 `events.txt`，同步生成**高对比展示帧 `vis_*.jpg`** 与**对齐训练格式的黑底 3 通道推理帧 `yolo_*.jpg`**。
- **低内存 eTraM 真实事件预处理与防 OOM 3 类训练**（`src/preprocess.py`, `src/train.py`）
  - 采用两级粗索引 + HDF5 磁盘按需切片（单文件近 10 亿事件也能在 `< 150 MB` 内存下完成预处理）；
  - 统一 8 类 → 3 类映射（`pedestrian`、`vehicle`、`micromobility`），窗口中心单时间戳去重匹配，序列级划分防泄露；
  - 针对笔记本 6 GB 显存 + 16 GB 内存优化训练参数（`batch=4`, `workers=2`, `cache=False`, `amp=True`, `hsv_h/s/v=0.0`）。
- **PyQt5 实时同屏对比演示平台**（`src/gui.py`）
  - 支持 **普通视频模式**、**算法对比模式**、**v2e 对比模式**、**eTraM 真实事件模式** 四种模式；
  - RGB 侧过滤为 COCO 6 类交通参与物，v2e 推理与展示解耦，自动记录逐帧指标并一键导出图文对比报告。
- **真实定量评测与速度基准**
  - `scripts/eval_etram.py`：基于 `test_h5_2` 的 `*_bbox.npy` 真值计算 **mAP@0.5、mAP@0.5:0.95、各类别 AP、Precision、Recall、F1 与推理 FPS**；
  - `scripts/benchmark.py`：实测同一段视频下自研模拟器与 `v2e` 的端到端事件生成耗时与加速比。

---

## 2. 项目目录结构

> 注：`data/`、`train_h5_2/`、`test_h5_2/`、`models/`、`runs/` 下的数据集、测试视频和模型权重体积较大，仓库仅通过 `.gitkeep` 保留完整目录骨架，实际文件在本地保留且不纳入 Git 追踪。

```text
EventCamera/
├── src/                                  # 核心业务源码
│   ├── __init__.py
│   ├── gui.py                            # PyQt5 主界面入口（4 种工作模式）
│   ├── simulator.py                      # 自研帧差法事件模拟器 (EventSimulator)
│   ├── frames.py                         # 统一 BGR 3 通道事件帧生成工具
│   ├── preprocess.py                     # 低内存 eTraM HDF5 事件集预处理（3 类 YOLO 格式）
│   ├── train.py                          # 防 OOM 3 类 YOLOv8m 迁移学习训练脚本
│   ├── metrics.py                        # 对比指标与单模态统计、图表/CSV/报告生成
│   └── utils.py                          # 路径解析、类别映射与等比缩放工具
│
├── scripts/                              # 独立 CLI 工具、评测与基准脚本
│   ├── __init__.py
│   ├── run_v2e.py                        # 调用 v2e 并流式输出 vis_*.jpg 与 yolo_*.jpg
│   ├── eval_etram.py                     # eTraM 测试集真值定量评测 (mAP / P / R / F1 / FPS)
│   └── benchmark.py                      # EventSimulator vs v2e 端到端生成速度基准
│
├── configs/
│   └── dataset.yaml                      # 3 类 YOLO 数据集配置（相对路径）
│
├── notebooks/
│   └── colab_train.ipynb                 # Google Colab Pro (L4/A100) + Drive 一键训练与评测笔记本
│
├── result/                               # 基线对比实验报告与图表输出（cut2 / rain1 / road3）
├── data/                                 # 数据目录骨架（本地存放原始视频与预处理结果）
│   ├── raw/
│   │   ├── annotations/                  # eTraM 标注文件 (*_bbox.npy)
│   │   └── h5/                           # eTraM 原始 HDF5 事件文件 (*_td.h5)
│   └── processed/
│       ├── etram_3class_v3/              # 预处理后的干净 3 类 YOLO 训练/验证集
│       ├── events/                       # 自研模拟器生成的 .npz 事件流
│       ├── v2e_events/                   # v2e 生成的 events.txt
│       └── v2e_frames/                   # v2e 生成的 vis_*.jpg 与 yolo_*.jpg
├── train_h5_2/                           # eTraM 官方 3 类白天训练集目录骨架 (*_td.h5 & *_bbox.npy)
├── test_h5_2/                            # eTraM 夜间测试集目录骨架 (*_td.h5 & *_bbox.npy)
├── models/                               # 预训练基础权重目录骨架 (如 yolov8m.pt)
├── runs/detect/                          # YOLO 训练输出与最佳权重目录骨架 (best.pt)
├── requirements.txt                      # Python 依赖清单
├── .gitignore
└── README.md
```

---

## 3. 环境配置与快速启动

### 硬件与软件环境
- **GPU**：NVIDIA RTX 3060 Laptop (6GB 显存) 及以上（CUDA 12.1）
- **环境**：Windows 10/11，Python 3.10+，PyTorch 2.5.1+cu121

### 安装依赖

```bash
pip install -r requirements.txt
# 若需手动安装 CUDA 版 PyTorch：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

如需运行 `v2e` 物理仿真，可额外克隆并安装 [v2e](https://github.com/SensorsINI/v2e) 至项目根目录 `v2e/`：

```bash
cd v2e
pip install -e .
```

### 启动 GUI 实时对比系统

```bash
python src/gui.py
# 或以模块方式运行
python -m src.gui
```

### Google Colab Pro 云端训练（推荐大算力 + 5TB Google Drive）

若拥有 Google Colab Pro 与 Google Drive 存储，可直接在浏览器中一键打开训练笔记本完成全量数据预处理、GPU 训练与真值评测，再将训好的 `best.pt` 下载回本地供 `src/gui.py` 演示：

- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/starttomo/EventCamera/blob/main/notebooks/colab_train.ipynb)
- 本地路径：[notebooks/colab_train.ipynb](notebooks/colab_train.ipynb)

---

## 4. 使用流程指南

### 4.1 3 通道事件表征规范

本项目中 eTraM 预处理、自研在线仿真与 v2e 对齐推理帧均采用一致的 **OpenCV BGR 3 通道布局**：

| 通道索引 | 物理含义 | 数值范围 |
|---|---|---|
| `ch0 (B)` | 正极性事件（亮度上升） | `0` 或 `255` |
| `ch1 (G)` | 负极性事件（亮度下降） | `0` 或 `255` |
| `ch2 (R)` | 经 5×5 高斯模糊并归一化的事件密度图 | `0 ~ 255` |

### 4.2 eTraM 数据集预处理与模型训练

1. 将 eTraM 分片放入 `train_h5_2/`（或 `data/raw/h5/`）。脚本会自动优先读取同目录 `*_bbox.npy` 并识别 3 类/8 类标注。
2. 运行低内存预处理脚本（25 ms 时间窗切片、窗口中心最近单时间戳匹配、自动按序列划分 `train/val`）：

| 3 类 ID | 类别名称 | 包含的 eTraM 原始类别 |
|---|---|---|
| `0` | `pedestrian` | Pedestrian |
| `1` | `vehicle` | Car, Bus, Truck, Tram |
| `2` | `micromobility` | Bicycle, Motorbike, Wheelchair |

```bash
python src/preprocess.py --h5-root train_h5_2 --output-dir data/processed/etram_3class_v3
```

3. 启动 3 类 YOLOv8m 训练（权重保存至 `runs/detect/etram_3class_v3_full/weights/best.pt`）：

```bash
python src/train.py
```

### 4.3 生成 v2e 仿真帧（展示帧 + 对齐模型推理帧）

```bash
# 从视频运行 v2e 并同步生成 vis_*.jpg 与 yolo_*.jpg
python scripts/run_v2e.py --video data/raw/低光.mp4 --output_name cut2

# 若已有 events.txt，跳过 v2e 仅快速补全 vis_*.jpg 与 yolo_*.jpg
python scripts/run_v2e.py --video data/raw/低光.mp4 --output_name cut2 --skip_v2e
```

### 4.4 定量评测与速度基准

- **eTraM 夜间测试集真值评测**（计算 mAP@0.5、mAP@0.5:0.95、Precision、Recall、F1 与 FPS）：

```bash
python scripts/eval_etram.py
# 快速抽样验证或导出可视化检测图：
python scripts/eval_etram.py --max-files 2 --save-vis
```

- **自研模拟器 vs v2e 端到端生成速度基准测试**：

```bash
python scripts/benchmark.py --video data/raw/road1.mp4 --max-frames 300 --disable-slomo
```

---

## 5. 基线对比实验结果（`result/`）

下表记录了初版管线在三种典型交通视频场景下通过 GUI 导出的基线对比数据（报告与图表位于 `result/`）：

| 场景目录 | 场景说明 | 记录帧数 | RGB 平均检测 (个/帧) | Event 平均检测 (个/帧) | 数量比 | RGB 稳定性 | Event 稳定性 | 综合优势评分 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `result/cut2/` | 低光照场景 | 776 | 0.1 | 0.4 | 3.45 | 0.260 | 0.342 | **1.40** |
| `result/rain1/` | 雨天场景 | 591 | 1.1 | 1.3 | 1.10 | 0.521 | 0.494 | 0.89 |
| `result/road3/` | 正常光照场景 | 694 | 13.3 | 2.6 | 0.19 | 0.812 | 0.468 | 0.46 |

> 注：以上基线数据采集于管线对齐前（当时 v2e 直接使用 `vis_*.jpg` 渲染图推理，且 RGB 侧包含 COCO 全 80 类）；使用 `scripts/run_v2e.py --skip_v2e` 补齐 `yolo_*.jpg` 并在新版 GUI 下重新测试，可获得口径对齐后的新一组对比结果。

---

## 6. 关键参数速查

| 模块 | 参数 | 默认值 | 说明 |
|---|---|---|---|
| 事件模拟 | `threshold` | `0.035` | 像素亮度对比度触发阈值 |
| 事件模拟 | `noise_threshold` | `0.008` | 最小噪声阈值下限 |
| 切片窗口 | `time_window_us` | `25000` | eTraM 切片时间窗（25 ms） |
| 训练配置 | `imgsz / batch / workers / epochs` | `640 / 4 / 2 / 60` | 适配 6GB 显存 + 16GB 内存，禁用 HSV 抖动 |
| 检测阈值 | `rgb_conf / event_conf` | `0.45 / 0.25` | RGB 仅统计交通 6 类 |
| GUI 加速 | `yolo_skip` | `3` | 每 3 帧运行 1 次 YOLO，中间帧复用结果 |
