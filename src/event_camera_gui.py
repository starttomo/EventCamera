# src/event_camera_gui.py
import os
import sys
import time
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import h5py
import numpy as np
import torch
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from ultralytics import YOLO

from src.event_simulator import EventSimulator
from src.metrics import ComparisonMetrics
from src.utils import (
    COCO_TRAFFIC_CLASS_IDS,
    get_event_model_path,
    get_project_root,
    get_rgb_model_path,
    letterbox_resize,
)

ROOT = get_project_root()
TEST_H5_DIR = ROOT / "test_h5_2"


class EventCameraGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("事件相机 vs 传统帧相机 实时对比系统")
        self.resize(1680, 920)

        self.rgb_model = None
        self.event_model = None
        self._load_models()

        self.simulator = EventSimulator(threshold=0.035, noise_threshold=0.008, downscale=False)

        # 视频模式
        self.cap = None
        self.prev_gray = None

        # eTraM 模式
        self.etram_events = None
        self.etram_timestamps = None
        self.etram_time_bins = None
        self.etram_indices = None
        self.etram_height = 0
        self.etram_width = 0

        self.frame_idx = 0
        self.is_playing = False
        self.mode = None  # 'video' | 'etram' | 'v2e' | 'compare'
        self.yolo_skip = 3  # 每 N 帧跑一次 YOLO，中间帧复用结果
        self._cached_rgb_annotated = None
        self._cached_event_vis = None
        self._cached_rgb_cnt = 0
        self._cached_event_cnt = 0

        # v2e 模式（显示 vis_*.jpg，推理优先使用对齐训练格式的 yolo_*.jpg）
        self.v2e_frames = None
        self.v2e_yolo_frames = None
        self.v2e_has_yolo_frames = False
        self.v2e_video_cap = None

        # 算法对比模式
        self.compare_cap = None
        self.compare_v2e_frames = None
        self.compare_v2e_yolo_frames = None
        self.compare_v2e_has_yolo_frames = False
        self.compare_timing = {"ours": [], "v2e_io": []}

        # 统一检测参数（RGB 侧仅过滤交通参与物类别，保证对比口径一致）
        self.rgb_conf = 0.45
        self.rgb_traffic_classes = COCO_TRAFFIC_CLASS_IDS
        self.event_conf = 0.25
        self.event_conf_v2e = 0.20

        # 对比指标
        self.metrics = ComparisonMetrics()

        # 当前加载路径
        self.current_video_path = None
        self.current_v2e_dir = None

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frames)

        self.init_ui()

    def _load_models(self):
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"设备: {device.upper()}")

            rgb_path = get_rgb_model_path()
            self.rgb_model = YOLO(rgb_path)
            self.rgb_model.to(device)
            print(f"RGB 模型加载成功: {rgb_path}")

            event_pt = get_event_model_path()
            if event_pt is not None:
                self.event_model = YOLO(str(event_pt))
                self.event_model.to(device)
                print(f"Event 模型加载成功: {event_pt}")
            else:
                self.event_model = None
                print("Event 模型未找到")
        except Exception as e:
            print(f"模型加载失败: {e}")

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        video_layout = QVBoxLayout()
        self.rgb_label = self._create_group("传统帧相机 (RGB + YOLO)", video_layout)
        self.event_label = self._create_group("事件相机 (Event + YOLO)", video_layout)

        btn_layout = QHBoxLayout()

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["普通视频模式", "算法对比模式", "v2e对比模式", "eTraM真实事件"])
        self.mode_combo.setToolTip("选择事件生成模式（需先加载视频）")
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        btn_layout.addWidget(QLabel("模式:"))
        btn_layout.addWidget(self.mode_combo)

        btn_layout.addWidget(self._create_button("选择视频", self.select_video))
        btn_layout.addWidget(self._create_button("加载eTraM测试集", self.load_etram))
        btn_layout.addWidget(self._create_button("加载v2e直方图", self.load_v2e))
        btn_layout.addWidget(self._create_button("播放/暂停", self.toggle_play))
        btn_layout.addWidget(self._create_button("重置", self.reset_video))
        btn_layout.addWidget(self._create_button("对比加载", self.load_comparison))

        video_layout.addLayout(btn_layout)
        main_layout.addLayout(video_layout, stretch=7)

        info_layout = QVBoxLayout()
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.vehicle_count_label = QLabel("RGB: 0 | Event: 0")
        self.vehicle_count_label.setStyleSheet("font-size: 18px; color: lime; font-weight: bold;")
        info_layout.addWidget(self.info_text)
        info_layout.addWidget(self.vehicle_count_label)

        metrics_group = QGroupBox("对比指标")
        metrics_layout = QVBoxLayout()

        self.status_label = QLabel("状态: 未记录")
        self.status_label.setStyleSheet("font-size: 12px; color: yellow;")
        metrics_layout.addWidget(self.status_label)

        self.generate_report_btn = QPushButton("生成对比报告")
        self.generate_report_btn.setStyleSheet("font-size: 14px; padding: 8px;")
        self.generate_report_btn.clicked.connect(self.generate_comparison_report)
        self.generate_report_btn.setEnabled(False)
        metrics_layout.addWidget(self.generate_report_btn)

        self.params_label = QLabel(
            f"检测参数: RGB conf={self.rgb_conf} (交通类) | Event conf={self.event_conf}"
        )
        self.params_label.setStyleSheet("font-size: 11px; color: gray;")
        metrics_layout.addWidget(self.params_label)

        metrics_group.setLayout(metrics_layout)
        info_layout.addWidget(metrics_group)

        main_layout.addLayout(info_layout, stretch=3)
        self.log("GUI 初始化完成")

    def _create_button(self, text, slot):
        btn = QPushButton(text)
        btn.clicked.connect(slot)
        return btn

    def _create_group(self, title, parent):
        group = QGroupBox(title)
        layout = QVBoxLayout()
        label = QLabel()
        label.setAlignment(Qt.AlignCenter)
        label.setMinimumSize(820, 460)
        label.setStyleSheet("background-color: black;")
        layout.addWidget(label)
        group.setLayout(layout)
        parent.addWidget(group)
        return label

    def log(self, msg):
        self.info_text.append(msg)
        self.info_text.verticalScrollBar().setValue(self.info_text.verticalScrollBar().maximum())

    def _release_captures(self):
        for attr in ("cap", "v2e_video_cap", "compare_cap"):
            cap = getattr(self, attr, None)
            if cap is not None:
                cap.release()
                setattr(self, attr, None)

    def _reset_session_state(self):
        """切换视频或模式时清理旧视频句柄、缓存和历史指标，防止报告串数据"""
        self.timer.stop()
        self.is_playing = False
        self._release_captures()

        self.prev_gray = None
        self.frame_idx = 0
        self._cached_rgb_annotated = None
        self._cached_event_vis = None
        self._cached_rgb_cnt = 0
        self._cached_event_cnt = 0

        self.etram_events = None
        self.etram_timestamps = None
        self.etram_time_bins = None
        self.etram_indices = None

        self.v2e_frames = None
        self.v2e_yolo_frames = None
        self.v2e_has_yolo_frames = False

        self.compare_v2e_frames = None
        self.compare_v2e_yolo_frames = None
        self.compare_v2e_has_yolo_frames = False
        self.compare_timing = {"ours": [], "v2e_io": []}

        self.metrics.reset()
        if hasattr(self, "status_label"):
            self.status_label.setText("状态: 未记录")
            self.status_label.setStyleSheet("font-size: 12px; color: yellow;")
        if hasattr(self, "generate_report_btn"):
            self.generate_report_btn.setEnabled(False)
        if hasattr(self, "vehicle_count_label"):
            self.vehicle_count_label.setText("RGB: 0 | Event: 0")

    def _resolve_v2e_yolo_frames(self, vis_frames):
        """查找与 vis_*.jpg 同目录且同帧号对应的 yolo_*.jpg 推理帧"""
        if not vis_frames:
            return None, False
        yolo_frames = []
        for vis_path in vis_frames:
            yolo_path = vis_path.with_name(vis_path.name.replace("vis_", "yolo_", 1))
            if not yolo_path.exists():
                return None, False
            yolo_frames.append(yolo_path)
        return yolo_frames, True

    def _on_mode_changed(self, mode):
        """模式切换回调"""
        if mode == "算法对比模式":
            self.log("💡 算法对比模式：上方显示自研算法（实时生成），下方显示 v2e（预生成帧）")
            self.rgb_label.parent().setTitle("自研算法 (实时帧差)")
            self.event_label.parent().setTitle("v2e算法 (预生成帧)")
        elif mode == "eTraM真实事件":
            self.rgb_label.parent().setTitle("eTraM 事件密度伪彩色图")
            self.event_label.parent().setTitle("eTraM 真实事件 (Event + YOLO)")
        else:
            self.rgb_label.parent().setTitle("传统帧相机 (RGB + YOLO)")
            self.event_label.parent().setTitle("事件相机 (Event + YOLO)")

    def load_comparison(self):
        """便捷对比加载：自动加载同一视频的两种模式"""
        if not self.current_video_path:
            self.log("请先选择一个视频文件")
            self.select_video()
            return

        mode = self.mode_combo.currentText()
        if mode == "普通视频模式":
            self.log(f"切换到普通视频模式: {self.current_video_path.name}")
            self._load_video_mode(self.current_video_path)
        elif mode == "算法对比模式":
            self.log(f"切换到算法对比模式: {self.current_video_path.name}")
            self._load_compare_mode(self.current_video_path)
        elif mode == "v2e对比模式":
            if self.current_v2e_dir and self.current_v2e_dir.exists():
                self.log(f"切换到v2e对比模式: {self.current_v2e_dir.name}")
                self._load_v2e_mode(str(self.current_v2e_dir), self.current_video_path)
            else:
                self.log("未找到对应的v2e数据，请先使用v2e工具生成")
                self.load_v2e()
        else:
            self.log("请使用'加载eTraM测试集'按钮加载真实事件数据")

    def _load_compare_mode(self, video_path):
        """加载算法对比模式"""
        self._reset_session_state()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            self.log(f"无法打开视频: {video_path}")
            return False
        self.cap = cap

        v2e_dir = ROOT / "data/processed/v2e_frames" / video_path.stem
        if v2e_dir.exists():
            self.compare_v2e_frames = sorted(v2e_dir.glob("vis_*.jpg"))
            self.compare_v2e_yolo_frames, self.compare_v2e_has_yolo_frames = self._resolve_v2e_yolo_frames(
                self.compare_v2e_frames
            )
            self.log(f"找到v2e预生成数据: {len(self.compare_v2e_frames)}帧")
            if self.compare_v2e_has_yolo_frames:
                self.log("✅ v2e 已匹配训练格式3通道推理帧 (yolo_*.jpg)，推理与显示解耦")
            else:
                self.log(
                    f"⚠️ 未找到 yolo_*.jpg，退回使用 vis_*.jpg 推理；建议运行: "
                    f"python scripts/test_v2e.py --video \"{video_path}\" --skip_v2e"
                )
        else:
            self.compare_v2e_frames = None
            self.log("未找到v2e数据，下方窗口将显示空帧")

        self.mode = "compare"
        self.rgb_label.parent().setTitle("自研算法 (实时帧差)")
        self.event_label.parent().setTitle("v2e算法 (预生成帧)")

        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.log(f"✅ 算法对比模式加载成功: {video_path.name} ({total}帧)")
        self.log("   上方: 自研算法 (实时帧差)")
        self.log("   下方: v2e算法 (预生成帧)")
        return True

    def _load_video_mode(self, video_path):
        """统一加载视频模式"""
        self._reset_session_state()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            self.log(f"无法打开视频: {video_path}")
            return False

        self.cap = cap
        self.mode = "video"
        self.rgb_label.parent().setTitle("传统帧相机 (RGB + YOLO)")
        self.event_label.parent().setTitle("事件相机 (Event + YOLO)")

        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.log(f"✅ 普通视频模式加载成功: {video_path.name} ({total}帧)")
        self.log(f"   事件生成: 实时帧差模拟 (threshold={self.simulator.threshold})")
        self.log(f"   检测置信度: RGB={self.rgb_conf} (交通类), Event={self.event_conf}")
        return True

    def _load_v2e_mode(self, v2e_dir, video_path):
        """统一加载v2e对比模式"""
        self._reset_session_state()

        folder_path = Path(v2e_dir)
        vis_frames = sorted(folder_path.glob("vis_*.jpg"))
        if not vis_frames:
            self.log(f"❌ v2e文件夹中没有vis_*.jpg文件: {folder_path}")
            return False

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            self.log(f"❌ 无法打开视频: {video_path}")
            return False

        self.v2e_frames = vis_frames
        self.v2e_yolo_frames, self.v2e_has_yolo_frames = self._resolve_v2e_yolo_frames(vis_frames)
        self.v2e_video_cap = cap
        self.mode = "v2e"
        self.rgb_label.parent().setTitle("传统帧相机 (RGB + YOLO)")
        self.event_label.parent().setTitle("事件相机 (v2e + YOLO)")

        self.log("✅ v2e对比模式加载成功")
        self.log(f"   原始视频: {video_path.name}")
        self.log(f"   直方图帧数: {len(self.v2e_frames)}")
        if self.v2e_has_yolo_frames:
            self.log("✅ 已匹配训练格式3通道推理帧 (yolo_*.jpg)，推理与显示解耦")
            self.log(f"   检测置信度: RGB={self.rgb_conf} (交通类), Event={self.event_conf} (对齐模型格式)")
        else:
            self.log(
                f"⚠️ 未找到 yolo_*.jpg，退回使用 vis_*.jpg 推理；建议运行: "
                f"python scripts/test_v2e.py --video \"{video_path}\" --skip_v2e"
            )
            self.log(f"   检测置信度: RGB={self.rgb_conf} (交通类), Event={self.event_conf_v2e} (v2e兼容阈值)")
        return True

    # ==================== eTraM 测试集模式 ====================
    def load_etram(self):
        file, _ = QFileDialog.getOpenFileName(
            self, "选择eTraM测试H5文件", str(TEST_H5_DIR), "H5 (*.h5)"
        )
        if not file:
            return

        self._reset_session_state()

        h5_path = Path(file)
        self.log(f"加载: {h5_path.name}")

        with h5py.File(h5_path, "r") as f:
            eg = f["events"]
            self.etram_height = int(eg["height"][()])
            self.etram_width = int(eg["width"][()])
            n = len(eg["t"])
            self.etram_events = np.zeros(
                n,
                dtype=[("x", np.uint16), ("y", np.uint16), ("p", np.int16), ("t", np.int64)],
            )
            self.etram_events["x"] = eg["x"][:]
            self.etram_events["y"] = eg["y"][:]
            self.etram_events["p"] = eg["p"][:]
            self.etram_events["t"] = eg["t"][:]

        timestamps = self.etram_events["t"].astype(np.float64)
        min_t, max_t = timestamps.min(), timestamps.max()
        time_window = 25000
        time_bins = np.arange(min_t, max_t + time_window, time_window)
        self.etram_time_bins = time_bins
        self.etram_timestamps = timestamps
        self.etram_indices = list(range(0, len(time_bins) - 1, 4))

        self.mode = "etram"
        self.rgb_label.parent().setTitle("eTraM 事件密度伪彩色图")
        self.event_label.parent().setTitle("eTraM 真实事件 (Event + YOLO)")

        self.log(f"分辨率: {self.etram_width}x{self.etram_height} | 事件数: {n:,} | 帧数: {len(self.etram_indices)}")
        self.log("加载完成，点击播放")

    # ==================== v2e 对比模式 ====================
    def load_v2e(self):
        """加载 v2e 生成的直方图帧 + 对应原始视频"""
        frames_dir = ROOT / "data/processed/v2e_frames"
        folder = QFileDialog.getExistingDirectory(self, "选择 v2e 直方图文件夹", str(frames_dir))
        if not folder:
            return

        folder_path = Path(folder)
        vis_frames = sorted(folder_path.glob("vis_*.jpg"))
        if not vis_frames:
            self.log(f"❌ 文件夹中没有 vis_*.jpg 文件: {folder_path}")
            return

        video_name = folder_path.name
        raw_video = ROOT / "data/raw" / f"{video_name}.mp4"
        if not raw_video.exists():
            for ext in [".avi", ".mov", ".mp4"]:
                candidate = ROOT / "data/raw" / f"{video_name}{ext}"
                if candidate.exists():
                    raw_video = candidate
                    break

        if not raw_video.exists():
            self.log(f"⚠️ 未找到对应视频 {video_name}，请手动选择")
            raw_video_str, _ = QFileDialog.getOpenFileName(
                self, "选择对应的原始视频", str(ROOT / "data/raw"), "Video (*.mp4 *.avi *.mov)"
            )
            if not raw_video_str:
                return
            raw_video = Path(raw_video_str)

        self.current_video_path = raw_video
        self.current_v2e_dir = folder_path
        self._load_v2e_mode(str(folder_path), raw_video)

    # ==================== 普通视频模式 ====================
    def select_video(self):
        raw_dir = ROOT / "data/raw"
        file, _ = QFileDialog.getOpenFileName(self, "选择视频", str(raw_dir), "Video (*.mp4 *.avi *.mov)")
        if not file:
            return

        self.current_video_path = Path(file)
        possible_v2e = ROOT / "data/processed/v2e_frames" / self.current_video_path.stem
        if possible_v2e.exists():
            self.current_v2e_dir = possible_v2e
            self.log(f"找到对应的v2e数据: {self.current_v2e_dir.name}")
        else:
            self.current_v2e_dir = None
            self.log("未找到v2e数据，可使用'对比加载'按钮切换模式")

        self._load_video_mode(self.current_video_path)

    # ==================== eTraM辅助函数 ====================
    def _make_etram_frame(self, i):
        """从 eTraM 数据生成一帧 3 通道 BGR 事件图像（与训练一致: ch0=Pos, ch1=Neg, ch2=Density）"""
        idx = self.etram_indices[i]
        t_start = self.etram_time_bins[idx]
        t_end = (
            self.etram_time_bins[idx + 1]
            if idx + 1 < len(self.etram_time_bins)
            else self.etram_timestamps.max()
        )

        start_pos = int(np.searchsorted(self.etram_timestamps, t_start, side="left"))
        end_pos = int(np.searchsorted(self.etram_timestamps, t_end, side="left"))
        window = self.etram_events[start_pos:end_pos]

        h, w = self.etram_height, self.etram_width
        img = np.zeros((h, w, 3), dtype=np.uint8)

        if len(window) < 18:
            return img

        y_all = np.clip(window["y"].astype(int), 0, h - 1)
        x_all = np.clip(window["x"].astype(int), 0, w - 1)
        pos_mask = window["p"] > 0
        neg_mask = window["p"] < 0

        if pos_mask.any():
            img[y_all[pos_mask], x_all[pos_mask], 0] = 255
        if neg_mask.any():
            img[y_all[neg_mask], x_all[neg_mask], 1] = 255

        count = np.zeros((h, w), dtype=np.float32)
        np.add.at(count, (y_all, x_all), 1)
        if count.max() > 0:
            count = cv2.GaussianBlur(count, (5, 5), 0)
            img[:, :, 2] = cv2.normalize(count, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        return img

    def _show_compare_summary(self):
        """显示算法对比总结（仅报告真实在线耗时与磁盘读取耗时）"""
        if not self.compare_timing["ours"]:
            return

        avg_ours_ms = float(np.mean(self.compare_timing["ours"])) * 1000.0
        total_ours_s = float(sum(self.compare_timing["ours"]))
        ours_fps = 1000.0 / max(avg_ours_ms, 1e-3)

        v2e_io = self.compare_timing["v2e_io"]
        avg_v2e_io_ms = float(np.mean(v2e_io)) * 1000.0 if v2e_io else 0.0

        summary = f"""
{'=' * 50}
    算法实时处理耗时统计
{'=' * 50}

处理帧数: {len(self.compare_timing['ours'])} 帧

【在线帧差仿真 (自研算法)】
- 单帧生成耗时: {avg_ours_ms:.2f} ms/帧 ({ours_fps:.1f} FPS)
- 累计生成耗时: {total_ours_s:.2f} 秒

【离线 v2e 预生成帧加载】
- 磁盘读取耗时: {avg_v2e_io_ms:.2f} ms/帧
- 说明: 此处 v2e 为预先离线生成好的图像读取，
  如需端到端真实事件生成耗时对比，请运行:
  python scripts/benchmark_simulators.py --video <视频路径>
{'=' * 50}
"""
        self.log(summary)

    # ==================== 通用控制 ====================
    def toggle_play(self):
        if self.mode is None:
            self.log("请先选择视频、加载eTraM测试集或加载v2e对比")
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            if not self.metrics.is_recording:
                self.metrics.start_recording()
                self.status_label.setText("状态: 记录中...")
                self.status_label.setStyleSheet("font-size: 12px; color: #00FF00;")
                self.log("开始自动记录检测数据")
            self.timer.start(28)
        else:
            self.timer.stop()

    def reset_video(self):
        if self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if self.v2e_video_cap:
            self.v2e_video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if self.compare_cap:
            self.compare_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.prev_gray = None
        self.frame_idx = 0
        self.is_playing = False
        self.timer.stop()
        self._cached_rgb_annotated = None
        self._cached_event_vis = None
        self._cached_rgb_cnt = 0
        self._cached_event_cnt = 0
        self.compare_timing = {"ours": [], "v2e_io": []}

        self.metrics.reset()
        self.status_label.setText("状态: 未记录")
        self.status_label.setStyleSheet("font-size: 12px; color: yellow;")
        self.generate_report_btn.setEnabled(False)
        self.vehicle_count_label.setText("RGB: 0 | Event: 0")

    # ==================== 主循环 ====================
    def update_frames(self):
        if not self.is_playing:
            return

        run_yolo = self.frame_idx % self.yolo_skip == 0
        rgb_cnt = self._cached_rgb_cnt
        event_cnt = self._cached_event_cnt
        rgb_annotated = None
        event_vis = None

        if self.mode == "etram":
            if self.frame_idx >= len(self.etram_indices):
                self.log("播放结束")
                self.toggle_play()
                return

            event_img = self._make_etram_frame(self.frame_idx)
            h, w = self.etram_height, self.etram_width

            event_vis = np.zeros((h, w, 3), dtype=np.uint8)
            mask = (event_img[:, :, 0] > 0) | (event_img[:, :, 1] > 0)
            event_vis[mask] = [255, 255, 255]

            if run_yolo:
                try:
                    if self.event_model:
                        res_e = self.event_model(event_img, conf=self.event_conf, iou=0.45, verbose=False)
                        self._cached_event_cnt = len(res_e[0].boxes)
                        if self._cached_event_cnt > 0:
                            event_vis = res_e[0].plot(img=event_vis, line_width=3)
                        self._cached_event_vis = event_vis.copy()

                        if self.metrics.is_recording:
                            self.metrics.add_frame(None, res_e, self.frame_idx)
                            self.status_label.setText(f"状态: 记录中... ({self.metrics.frame_count}帧)")
                except Exception as e:
                    self.log(f"检测错误: {e}")
            elif self._cached_event_vis is not None:
                event_vis = self._cached_event_vis.copy()
            event_cnt = self._cached_event_cnt

            rgb_annotated = cv2.applyColorMap(
                cv2.cvtColor(event_img, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET
            )

        elif self.mode == "compare":
            if not self.cap:
                return
            ret, rgb_frame = self.cap.read()
            if not ret:
                self.log("播放结束")
                self._show_compare_summary()
                self.toggle_play()
                return

            h, w = rgb_frame.shape[:2]

            # 上方：自研算法（实时帧差）
            t_start = time.perf_counter()
            if self.prev_gray is None:
                event_img_ours = np.zeros((h, w, 3), dtype=np.uint8)
                self.prev_gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            else:
                event_img_ours, self.prev_gray = self.simulator.generate_3channel(
                    self.prev_gray, rgb_frame, h, w
                )
            t_ours = time.perf_counter() - t_start
            self.compare_timing["ours"].append(t_ours)

            rgb_annotated = np.zeros((h, w, 3), dtype=np.uint8)
            mask = (event_img_ours[:, :, 0] > 0) | (event_img_ours[:, :, 1] > 0)
            rgb_annotated[mask] = [255, 255, 255]

            # 下方：v2e 算法（预生成展示帧 + 对齐格式的推理帧）
            t_io_start = time.perf_counter()
            v2e_infer_img = None
            if self.compare_v2e_frames and self.frame_idx < len(self.compare_v2e_frames):
                event_vis = cv2.imread(str(self.compare_v2e_frames[self.frame_idx]))
                if event_vis is None:
                    event_vis = np.zeros((h, w, 3), dtype=np.uint8)
                if self.compare_v2e_has_yolo_frames and self.compare_v2e_yolo_frames:
                    v2e_infer_img = cv2.imread(str(self.compare_v2e_yolo_frames[self.frame_idx]))
            else:
                event_vis = np.zeros((h, w, 3), dtype=np.uint8)
            self.compare_timing["v2e_io"].append(time.perf_counter() - t_io_start)

            if v2e_infer_img is None:
                v2e_infer_img = event_vis
                v2e_conf = self.event_conf_v2e
            else:
                v2e_conf = self.event_conf

            if run_yolo:
                try:
                    if self.event_model:
                        res_ours = self.event_model(
                            event_img_ours, conf=self.event_conf, iou=0.45, verbose=False
                        )
                        self._cached_rgb_cnt = len(res_ours[0].boxes)
                        if self._cached_rgb_cnt > 0:
                            rgb_annotated = res_ours[0].plot(img=rgb_annotated, line_width=3)

                        res_v2e = None
                        if v2e_infer_img is not None and v2e_infer_img.sum() > 0:
                            res_v2e = self.event_model(
                                v2e_infer_img, conf=v2e_conf, iou=0.45, verbose=False
                            )
                            self._cached_event_cnt = len(res_v2e[0].boxes)
                            if self._cached_event_cnt > 0:
                                event_vis = res_v2e[0].plot(img=event_vis, line_width=3)
                        else:
                            self._cached_event_cnt = 0

                        self._cached_rgb_annotated = rgb_annotated.copy()
                        self._cached_event_vis = event_vis.copy()

                        if self.metrics.is_recording:
                            self.metrics.add_frame(res_ours, res_v2e, self.frame_idx)
                            self.status_label.setText(f"状态: 记录中... ({self.metrics.frame_count}帧)")
                except Exception as e:
                    self.log(f"检测错误: {e}")
            else:
                if self._cached_rgb_annotated is not None:
                    rgb_annotated = self._cached_rgb_annotated.copy()
                if self._cached_event_vis is not None:
                    event_vis = self._cached_event_vis.copy()

            rgb_cnt = self._cached_rgb_cnt
            event_cnt = self._cached_event_cnt

            if self.frame_idx % 10 == 0 and self.frame_idx > 0:
                avg_ours = float(np.mean(self.compare_timing["ours"][-10:])) * 1000.0
                avg_v2e_io = float(np.mean(self.compare_timing["v2e_io"][-10:])) * 1000.0
                self.params_label.setText(
                    f"实时耗时: 自研生成={avg_ours:.2f}ms/帧 ({1000.0 / max(avg_ours, 1e-3):.0f} FPS) | "
                    f"v2e磁盘读取={avg_v2e_io:.2f}ms/帧"
                )

        elif self.mode == "v2e":
            if self.frame_idx >= len(self.v2e_frames):
                self.log("播放结束")
                self.toggle_play()
                return

            ret, rgb_frame = self.v2e_video_cap.read()
            if not ret:
                self.log("视频播放结束")
                self.toggle_play()
                return

            event_vis = cv2.imread(str(self.v2e_frames[self.frame_idx]))
            if event_vis is None:
                self.frame_idx += 1
                return

            if self.v2e_has_yolo_frames and self.v2e_yolo_frames:
                infer_img = cv2.imread(str(self.v2e_yolo_frames[self.frame_idx]))
                if infer_img is None:
                    infer_img = event_vis
                    cur_event_conf = self.event_conf_v2e
                else:
                    cur_event_conf = self.event_conf
            else:
                infer_img = event_vis
                cur_event_conf = self.event_conf_v2e

            if run_yolo:
                try:
                    res = None
                    if self.rgb_model:
                        res = self.rgb_model(
                            rgb_frame,
                            conf=self.rgb_conf,
                            classes=self.rgb_traffic_classes,
                            verbose=False,
                        )
                        self._cached_rgb_annotated = res[0].plot(line_width=2)
                        self._cached_rgb_cnt = len(res[0].boxes)
                    else:
                        self._cached_rgb_annotated = rgb_frame.copy()

                    res_e = None
                    if self.event_model:
                        res_e = self.event_model(
                            infer_img, conf=cur_event_conf, iou=0.45, verbose=False
                        )
                        self._cached_event_cnt = len(res_e[0].boxes)
                        if self._cached_event_cnt > 0:
                            self._cached_event_vis = res_e[0].plot(
                                img=event_vis.copy(), line_width=3, font_size=1.2
                            )
                        else:
                            self._cached_event_vis = event_vis.copy()

                        if self.metrics.is_recording:
                            self.metrics.add_frame(res, res_e, self.frame_idx)
                            self.status_label.setText(f"状态: 记录中... ({self.metrics.frame_count}帧)")
                except Exception as e:
                    self.log(f"检测错误: {e}")
                    self._cached_rgb_annotated = rgb_frame.copy()

            rgb_annotated = self._cached_rgb_annotated if self._cached_rgb_annotated is not None else rgb_frame
            event_vis = self._cached_event_vis if self._cached_event_vis is not None else event_vis
            rgb_cnt = self._cached_rgb_cnt
            event_cnt = self._cached_event_cnt

        elif self.mode == "video":
            if not self.cap:
                return
            ret, rgb_frame = self.cap.read()
            if not ret:
                self.log("播放结束")
                self.toggle_play()
                return

            h, w = rgb_frame.shape[:2]

            if self.prev_gray is None:
                event_img = np.zeros((h, w, 3), dtype=np.uint8)
                self.prev_gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            else:
                event_img, self.prev_gray = self.simulator.generate_3channel(
                    self.prev_gray, rgb_frame, h, w
                )

            event_vis = np.zeros((h, w, 3), dtype=np.uint8)
            mask = (event_img[:, :, 0] > 0) | (event_img[:, :, 1] > 0)
            event_vis[mask] = [255, 255, 255]

            if run_yolo:
                try:
                    res = None
                    if self.rgb_model:
                        res = self.rgb_model(
                            rgb_frame,
                            conf=self.rgb_conf,
                            classes=self.rgb_traffic_classes,
                            verbose=False,
                        )
                        self._cached_rgb_annotated = res[0].plot(line_width=2)
                        self._cached_rgb_cnt = len(res[0].boxes)
                    else:
                        self._cached_rgb_annotated = rgb_frame.copy()

                    res_e = None
                    if self.event_model:
                        res_e = self.event_model(
                            event_img, conf=self.event_conf, iou=0.45, verbose=False
                        )
                        self._cached_event_cnt = len(res_e[0].boxes)
                        if self._cached_event_cnt > 0:
                            event_vis = res_e[0].plot(img=event_vis, line_width=3)
                        self._cached_event_vis = event_vis.copy()

                        if self.metrics.is_recording:
                            self.metrics.add_frame(res, res_e, self.frame_idx)
                            self.status_label.setText(f"状态: 记录中... ({self.metrics.frame_count}帧)")
                except Exception as e:
                    self.log(f"检测错误: {e}")
                    self._cached_rgb_annotated = rgb_frame.copy()

            rgb_annotated = self._cached_rgb_annotated if self._cached_rgb_annotated is not None else rgb_frame
            event_vis = self._cached_event_vis.copy() if self._cached_event_vis is not None else event_vis
            rgb_cnt = self._cached_rgb_cnt
            event_cnt = self._cached_event_cnt
        else:
            return

        if self.mode == "etram":
            self.vehicle_count_label.setText(f"eTraM Event: {event_cnt}")
        elif self.mode == "compare":
            self.vehicle_count_label.setText(f"自研: {rgb_cnt} | v2e: {event_cnt}")
        else:
            self.vehicle_count_label.setText(f"RGB: {rgb_cnt} | Event: {event_cnt}")

        def to_pixmap(img):
            letterboxed = letterbox_resize(img, 820, 460)
            rgb_img = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb_img.data, 820, 460, 820 * 3, QImage.Format_RGB888)
            return QPixmap.fromImage(qimg)

        if rgb_annotated is not None:
            self.rgb_label.setPixmap(to_pixmap(rgb_annotated))
        if event_vis is not None:
            self.event_label.setPixmap(to_pixmap(event_vis))

        if self.metrics.frame_count > 0:
            self.generate_report_btn.setEnabled(True)

        self.frame_idx += 1

    def generate_comparison_report(self):
        """生成对比或单模态检测报告"""
        if self.metrics.frame_count == 0:
            self.log("暂无记录数据，请先播放视频")
            return

        self.is_playing = False
        self.timer.stop()
        self.metrics.stop_recording()

        output_dir = QFileDialog.getExistingDirectory(self, "选择报告保存目录", str(ROOT))
        if not output_dir:
            self.log("已取消生成报告")
            return

        self.log("正在生成对比报告...")

        try:
            metrics = self.metrics.calculate_metrics(mode=self.mode)
            ascii_chart = self.metrics.generate_inline_chart(metrics, mode=self.mode)
            report_text = self.metrics.generate_report_text(metrics, mode=self.mode)

            if self.mode == "compare" and self.compare_timing["ours"]:
                avg_ours_ms = float(np.mean(self.compare_timing["ours"])) * 1000.0
                ours_fps = 1000.0 / max(avg_ours_ms, 1e-3)
                v2e_io = self.compare_timing["v2e_io"]
                avg_v2e_io_ms = float(np.mean(v2e_io)) * 1000.0 if v2e_io else 0.0
                report_text += f"""

{'=' * 50}
    算法实时处理耗时补充说明
{'=' * 50}

记录总帧数: {len(self.compare_timing['ours'])} 帧
- 自研在线帧差生成: {avg_ours_ms:.2f} ms/帧 ({ours_fps:.1f} FPS)
- v2e 预生成帧磁盘读取: {avg_v2e_io_ms:.2f} ms/帧
说明: 本对比界面中 v2e 使用离线预生成帧，如需端到端事件生成耗时对比，
      请运行独立基准脚本: python scripts/benchmark_simulators.py --video <视频>
{'=' * 50}
"""

            self.info_text.setText(report_text + "\n" + ascii_chart)

            chart_path = self.metrics.generate_charts(output_dir, metrics, mode=self.mode)
            self.log(f"详细对比图表已保存: {chart_path}")

            mini_chart_path = self.metrics.generate_mini_chart_png(output_dir, metrics, mode=self.mode)
            self.log(f"小型对比图表已保存: {mini_chart_path}")

            csv_path = self.metrics.export_to_csv(output_dir, metrics, mode=self.mode)
            self.log(f"指标数据已保存: {csv_path}")

            report_path = self.metrics.export_report_to_txt(output_dir, report_text)
            self.log(f"文本报告已保存: {report_path}")

            self.status_label.setText("状态: 报告已生成")
            self.status_label.setStyleSheet("font-size: 12px; color: #00FF00;")
            self.log("对比报告生成完成！")

        except Exception as e:
            self.log(f"生成报告时出错: {str(e)}")
            import traceback
            traceback.print_exc()

    def closeEvent(self, event):
        self.timer.stop()
        self._release_captures()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = EventCameraGUI()
    window.show()
    sys.exit(app.exec_())
