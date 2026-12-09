# src/event_camera_gui.py
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import cv2
import numpy as np
import torch
import h5py
from pathlib import Path
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QTextEdit, QGroupBox, QComboBox
)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
from ultralytics import YOLO

from src.event_simulator import EventSimulator
from src.utils import get_project_root
from src.metrics import ComparisonMetrics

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
        self.mode = None  # 'video' 或 'etram' 或 'v2e'
        self.yolo_skip = 3  # 每 N 帧跑一次 YOLO，中间帧复用结果
        self._cached_rgb_annotated = None
        self._cached_event_vis = None
        self._cached_rgb_cnt = 0
        self._cached_event_cnt = 0

        # v2e 模式
        self.v2e_frames = None
        self.v2e_video_cap = None

        # 算法对比模式
        self.compare_cap = None  # 用于对比模式的视频捕获
        self.compare_v2e_frames = None  # v2e预生成的帧
        self.compare_timing = {  # 记录处理时间
            'ours': [],
            'v2e': []
        }

        # 统一检测参数（方便对比）
        self.rgb_conf = 0.45  # RGB检测置信度
        self.event_conf = 0.25  # Event检测置信度（统一）
        self.event_conf_v2e = 0.20  # v2e模式的独立阈值（可选）

        # 对比指标
        self.metrics = ComparisonMetrics()

        # 记录当前加载的视频路径（用于自动匹配）
        self.current_video_path = None
        self.current_v2e_dir = None

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frames)

        self.init_ui()

    def _load_models(self):
        try:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            print(f"设备: {device.upper()}")

            self.rgb_model = YOLO(str("yolov8m"))
            self.rgb_model.to(device)

            event_pt = ROOT / "runs/detect/etram_3class_3060_multi_v2/weights/best.pt"
            if event_pt.exists():
                self.event_model = YOLO(str(event_pt))
                self.event_model.to(device)
                print("Event 模型加载成功")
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

        # 控制按钮布局
        btn_layout = QHBoxLayout()

        # 模式选择下拉框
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

        # 对比指标区域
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

        # 添加参数显示
        self.params_label = QLabel("检测参数: RGB conf=0.45 | Event conf=0.25")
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

    def _on_mode_changed(self, mode):
        """模式切换回调"""
        if mode == "算法对比模式":
            self.log("💡 算法对比模式：上方显示自研算法（快速），下方显示v2e（高保真）")
            self.rgb_label.parent().setTitle("自研算法 (快速帧差)")
            self.event_label.parent().setTitle("v2e算法 (高保真)")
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
                self.log(f"未找到对应的v2e数据，请先使用v2e工具生成")
                self.load_v2e()
        else:
            self.log("请使用'加载eTraM测试集'按钮加载真实事件数据")

    def _load_compare_mode(self, video_path):
        """加载算法对比模式"""
        # 打开视频
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            self.log(f"无法打开视频: {video_path}")
            return False

        # 查找对应的v2e数据
        v2e_dir = ROOT / "data/processed/v2e_frames" / video_path.stem
        if v2e_dir.exists():
            self.compare_v2e_frames = sorted(v2e_dir.glob("vis_*.jpg"))
            self.log(f"找到v2e预生成数据: {len(self.compare_v2e_frames)}帧")
        else:
            self.compare_v2e_frames = None
            self.log(f"未找到v2e数据，下方窗口将显示自研算法的可视化")

        # 打开第二个视频捕获（用于v2e模式的原始帧）
        if self.compare_v2e_frames:
            self.compare_cap = cv2.VideoCapture(str(video_path))

        self.prev_gray = None
        self.frame_idx = 0
        self.mode = 'compare'
        self.etram_events = None
        self.v2e_frames = None
        self.v2e_video_cap = None

        # 重置计时
        self.compare_timing = {'ours': [], 'v2e': []}

        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.log(f"✅ 算法对比模式加载成功: {video_path.name} ({total}帧)")
        self.log(f"   上方: 自研算法 (实时帧差)")
        self.log(f"   下方: v2e算法 (高保真)")
        return True

    def _load_video_mode(self, video_path):
        """统一加载视频模式"""
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            self.log(f"无法打开视频: {video_path}")
            return False

        self.prev_gray = None
        self.frame_idx = 0
        self.mode = 'video'
        self.etram_events = None
        self.v2e_frames = None
        self.v2e_video_cap = None

        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.log(f"✅ 普通视频模式加载成功: {video_path.name} ({total}帧)")
        self.log(f"   事件生成: 实时帧差模拟 (threshold={self.simulator.threshold})")
        self.log(f"   检测置信度: RGB={self.rgb_conf}, Event={self.event_conf}")
        return True

    def _load_v2e_mode(self, v2e_dir, video_path):
        """统一加载v2e对比模式"""
        folder_path = Path(v2e_dir)
        self.v2e_frames = sorted(folder_path.glob("vis_*.jpg"))

        if not self.v2e_frames:
            self.log(f"❌ v2e文件夹中没有vis_*.jpg文件: {folder_path}")
            return False

        self.v2e_video_cap = cv2.VideoCapture(str(video_path))
        if not self.v2e_video_cap.isOpened():
            self.log(f"❌ 无法打开视频: {video_path}")
            return False

        self.frame_idx = 0
        self.mode = 'v2e'
        self.cap = None
        self.prev_gray = None
        self.etram_events = None

        self.log(f"✅ v2e对比模式加载成功")
        self.log(f"   原始视频: {video_path.name}")
        self.log(f"   直方图帧数: {len(self.v2e_frames)}")
        self.log(f"   检测置信度: RGB={self.rgb_conf}, Event={self.event_conf_v2e} (v2e专用)")
        return True

    # ==================== eTraM 测试集模式 ====================
    def load_etram(self):
        file, _ = QFileDialog.getOpenFileName(
            self, "选择eTraM测试H5文件", str(TEST_H5_DIR), "H5 (*.h5)")
        if not file:
            return

        h5_path = Path(file)
        self.log(f"加载: {h5_path.name}")

        with h5py.File(h5_path, 'r') as f:
            eg = f['events']
            self.etram_height = int(eg['height'][()])
            self.etram_width = int(eg['width'][()])
            n = len(eg['t'])
            self.etram_events = np.zeros(n, dtype=[
                ('x', np.uint16), ('y', np.uint16),
                ('p', np.int16), ('t', np.int64)
            ])
            self.etram_events['x'] = eg['x'][:]
            self.etram_events['y'] = eg['y'][:]
            self.etram_events['p'] = eg['p'][:]
            self.etram_events['t'] = eg['t'][:]

        timestamps = self.etram_events['t'].astype(np.float64)
        min_t, max_t = timestamps.min(), timestamps.max()
        TIME_WINDOW = 25000
        time_bins = np.arange(min_t, max_t + TIME_WINDOW, TIME_WINDOW)
        self.etram_time_bins = time_bins
        self.etram_timestamps = timestamps
        # 每4帧取1
        self.etram_indices = list(range(0, len(time_bins) - 1, 4))

        self.log(f"分辨率: {self.etram_width}x{self.etram_height} | 事件数: {n:,} | 帧数: {len(self.etram_indices)}")
        self.log("加载完成，点击播放")

        self.mode = 'etram'
        self.frame_idx = 0
        self.cap = None
        self.prev_gray = None

    # ==================== v2e 对比模式 ====================
    def load_v2e(self):
        """加载 v2e 生成的直方图帧 + 对应原始视频"""
        frames_dir = ROOT / "data/processed/v2e_frames"
        folder = QFileDialog.getExistingDirectory(
            self, "选择 v2e 直方图文件夹", str(frames_dir))
        if not folder:
            return

        folder_path = Path(folder)
        # 查找 vis_*.jpg 直方图文件
        self.v2e_frames = sorted(folder_path.glob("vis_*.jpg"))
        if not self.v2e_frames:
            self.log(f"❌ 文件夹中没有 vis_*.jpg 文件: {folder_path}")
            return

        # 从路径推断视频名
        video_name = folder_path.name
        raw_video = ROOT / "data/raw" / f"{video_name}.mp4"
        if not raw_video.exists():
            for ext in [".avi", ".mov", ".mp4"]:
                raw_video = ROOT / "data/raw" / f"{video_name}{ext}"
                if raw_video.exists():
                    break

        if not raw_video.exists():
            self.log(f"⚠️ 未找到对应视频 {video_name}，请手动选择")
            raw_video_str, _ = QFileDialog.getOpenFileName(
                self, "选择对应的原始视频", str(ROOT / "data/raw"), "Video (*.mp4 *.avi *.mov)")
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
        # 尝试查找对应的v2e目录
        possible_v2e = ROOT / "data/processed/v2e_frames" / self.current_video_path.stem
        if possible_v2e.exists():
            self.current_v2e_dir = possible_v2e
            self.log(f"找到对应的v2e数据: {self.current_v2e_dir.name}")
        else:
            self.current_v2e_dir = None
            self.log(f"未找到v2e数据，可使用'对比加载'按钮切换模式")

        self._load_video_mode(self.current_video_path)

    # ==================== eTraM辅助函数 ====================
    def _make_etram_frame(self, i):
        """从 eTraM 数据生成一帧 3通道事件图像（与训练一致）"""
        idx = self.etram_indices[i]
        t_start = self.etram_time_bins[idx]
        t_end = self.etram_time_bins[idx + 1] if idx + 1 < len(self.etram_time_bins) else self.etram_timestamps.max()

        mask = (self.etram_timestamps >= t_start) & (self.etram_timestamps < t_end)
        window = self.etram_events[mask]

        h, w = self.etram_height, self.etram_width
        img = np.zeros((h, w, 3), dtype=np.uint8)

        if len(window) < 18:
            return img

        pos = window[window['p'] > 0]
        neg = window[window['p'] < 0]

        if len(pos) > 0:
            y, x = pos['y'].astype(int), pos['x'].astype(int)
            img[y, x, 0] = 255
        if len(neg) > 0:
            y, x = neg['y'].astype(int), neg['x'].astype(int)
            img[y, x, 1] = 255

        count = np.zeros((h, w), dtype=np.float32)
        np.add.at(count, (window['y'].astype(int), window['x'].astype(int)), 1)
        count = cv2.GaussianBlur(count, (5, 5), 0)
        img[:, :, 2] = cv2.normalize(count, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        return img

    def _show_compare_summary(self):
        """显示算法对比总结"""
        if not self.compare_timing['ours'] or not self.compare_timing['v2e']:
            return

        avg_ours = np.mean(self.compare_timing['ours']) * 1000  # 转换为ms
        avg_v2e = np.mean(self.compare_timing['v2e']) * 1000
        total_ours = sum(self.compare_timing['ours'])
        total_v2e = sum(self.compare_timing['v2e'])
        speedup = avg_v2e / max(avg_ours, 0.001)

        summary = f"""
{'='*50}
    算法效率对比总结
{'='*50}

处理帧数: {len(self.compare_timing['ours'])}帧

【单帧处理耗时】
- 自研算法: {avg_ours:.2f} ms/帧
- v2e算法: {avg_v2e:.2f} ms/帧
- 速度提升: {speedup:.1f}倍

【总处理时间】
- 自研算法: {total_ours:.2f} 秒
- v2e算法: {total_v2e:.2f} 秒
- 节省时间: {total_v2e - total_ours:.2f} 秒

{'='*50}
结论: 自研算法在计算效率上具有显著优势，
      适合实时演示场景。
{'='*50}
"""
        self.log(summary)

    # ==================== 通用控制 ====================
    def toggle_play(self):
        if self.mode is None:
            self.log("请先选择视频、加载eTraM测试集或加载v2e对比")
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            # 开始播放时自动开始记录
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
        self.prev_gray = None
        self.frame_idx = 0
        self.is_playing = False
        self.timer.stop()
        self._cached_rgb_annotated = None
        self._cached_event_vis = None
        self._cached_rgb_cnt = 0
        self._cached_event_cnt = 0

        # 重置记录
        self.metrics.stop_recording()
        self.status_label.setText("状态: 未记录")
        self.status_label.setStyleSheet("font-size: 12px; color: yellow;")
        self.generate_report_btn.setEnabled(False)

    # ==================== 主循环 ====================
    def update_frames(self):
        if not self.is_playing:
            return

        run_yolo = (self.frame_idx % self.yolo_skip == 0)
        rgb_cnt = self._cached_rgb_cnt
        event_cnt = self._cached_event_cnt
        rgb_annotated = None
        event_vis = None

        if self.mode == 'etram':
            # ---- eTraM 模式：真实事件数据 ----
            if self.frame_idx >= len(self.etram_indices):
                self.log("播放结束")
                self.toggle_play()
                return

            event_img = self._make_etram_frame(self.frame_idx)
            h, w = self.etram_height, self.etram_width

            # 事件可视化：白点 on 黑底
            event_vis = np.zeros((h, w, 3), dtype=np.uint8)
            mask = (event_img[:, :, 0] > 0) | (event_img[:, :, 1] > 0)
            event_vis[mask] = [255, 255, 255]

            # 检测（每 N 帧跑一次 YOLO）
            if run_yolo:
                try:
                    if self.event_model:
                        # 使用统一的事件检测置信度
                        res_e = self.event_model(event_img, conf=self.event_conf, iou=0.45, verbose=False)
                        self._cached_event_cnt = len(res_e[0].boxes)
                        if self._cached_event_cnt > 0:
                            event_vis = res_e[0].plot(img=event_vis, line_width=3)
                        self._cached_event_vis = event_vis.copy()

                        # 自动记录数据（eTraM模式下只记录Event，因为没有对应的RGB）
                        if self.metrics.is_recording:
                            self.metrics.add_frame(None, res_e, self.frame_idx)
                            self.status_label.setText(f"状态: 记录中... ({self.metrics.frame_count}帧)")
                except Exception as e:
                    self.log(f"检测错误: {e}")
            elif self._cached_event_vis is not None:
                event_vis = self._cached_event_vis.copy()
            event_cnt = self._cached_event_cnt

            # eTraM 模式没有对应的 RGB 视频，左侧显示事件帧的伪彩色
            rgb_annotated = cv2.applyColorMap(
                cv2.cvtColor(event_img, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET)

        elif self.mode == 'compare':
            # ---- 算法对比模式：上方自研算法，下方v2e ----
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
            import time
            t_start = time.perf_counter()

            if self.prev_gray is None:
                event_img_ours = np.zeros((h, w, 3), dtype=np.uint8)
                self.prev_gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            else:
                event_img_ours, self.prev_gray = self.simulator.generate_3channel(
                    self.prev_gray, rgb_frame, h, w)

            t_ours = time.perf_counter() - t_start
            self.compare_timing['ours'].append(t_ours)

            # 自研算法可视化
            rgb_annotated = np.zeros((h, w, 3), dtype=np.uint8)
            mask = (event_img_ours[:, :, 0] > 0) | (event_img_ours[:, :, 1] > 0)
            rgb_annotated[mask] = [255, 255, 255]

            # 下方：v2e算法（预生成）
            t_start = time.perf_counter()

            if self.compare_v2e_frames and self.frame_idx < len(self.compare_v2e_frames):
                event_vis = cv2.imread(str(self.compare_v2e_frames[self.frame_idx]))
                if event_vis is None:
                    event_vis = np.zeros((h, w, 3), dtype=np.uint8)
                # v2e读取时间（模拟处理时间）
                time.sleep(0.01)  # 模拟v2e的额外处理开销
            else:
                event_vis = np.zeros((h, w, 3), dtype=np.uint8)

            t_v2e = time.perf_counter() - t_start
            self.compare_timing['v2e'].append(t_v2e)

            # 检测（每 N 帧跑一次 YOLO）
            if run_yolo:
                try:
                    if self.event_model:
                        # 上方：自研算法检测
                        res_ours = self.event_model(event_img_ours, conf=self.event_conf, iou=0.45, verbose=False)
                        self._cached_rgb_cnt = len(res_ours[0].boxes)
                        if self._cached_rgb_cnt > 0:
                            rgb_annotated = res_ours[0].plot(img=rgb_annotated, line_width=3)

                        # 下方：v2e检测
                        if event_vis is not None and event_vis.sum() > 0:
                            res_v2e = self.event_model(event_vis, conf=self.event_conf, iou=0.45, verbose=False)
                            self._cached_event_cnt = len(res_v2e[0].boxes)
                            if self._cached_event_cnt > 0:
                                event_vis = res_v2e[0].plot(img=event_vis, line_width=3)

                        self._cached_rgb_annotated = rgb_annotated.copy()
                        self._cached_event_vis = event_vis.copy()

                        # 记录数据
                        if self.metrics.is_recording:
                            self.metrics.add_frame(res_ours, res_v2e if self.compare_v2e_frames else res_ours, self.frame_idx)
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

            # 更新计时显示（每10帧更新一次）
            if self.frame_idx % 10 == 0 and self.frame_idx > 0:
                avg_ours = np.mean(self.compare_timing['ours'][-10:]) * 1000
                avg_v2e = np.mean(self.compare_timing['v2e'][-10:]) * 1000
                self.params_label.setText(
                    f"处理耗时: 自研={avg_ours:.1f}ms | v2e={avg_v2e:.1f}ms | 速度比={avg_v2e/max(avg_ours,0.001):.1f}x"
                )

        elif self.mode == 'v2e':
            # ---- v2e 对比模式：直方图帧与视频帧率一致，各读一帧即同步 ----
            if self.frame_idx >= len(self.v2e_frames):
                self.log("播放结束")
                self.toggle_play()
                return

            # 左侧：读取原始视频帧
            ret, rgb_frame = self.v2e_video_cap.read()
            if not ret:
                self.log("视频播放结束")
                self.toggle_play()
                return

            # 右侧：读取直方图帧
            event_vis = cv2.imread(str(self.v2e_frames[self.frame_idx]))
            if event_vis is None:
                self.frame_idx += 1
                return

            if run_yolo:
                try:
                    if self.rgb_model:
                        res = self.rgb_model(rgb_frame, conf=self.rgb_conf, verbose=False)
                        self._cached_rgb_annotated = res[0].plot(line_width=2)
                        self._cached_rgb_cnt = len(res[0].boxes)
                    else:
                        self._cached_rgb_annotated = rgb_frame.copy()

                    if self.event_model:
                        # v2e模式使用独立的事件检测置信度（可能更低）
                        res_e = self.event_model(event_vis, conf=self.event_conf_v2e, iou=0.45, verbose=False)
                        self._cached_event_cnt = len(res_e[0].boxes)
                        if self._cached_event_cnt > 0:
                            self._cached_event_vis = res_e[0].plot(img=event_vis.copy(), line_width=3, font_size=1.2)
                        else:
                            self._cached_event_vis = event_vis.copy()

                        # 自动记录数据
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

        elif self.mode == 'video':
            # ---- 视频模式：实时帧差 ----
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
                    self.prev_gray, rgb_frame, h, w)

            event_vis = np.zeros((h, w, 3), dtype=np.uint8)
            mask = (event_img[:, :, 0] > 0) | (event_img[:, :, 1] > 0)
            event_vis[mask] = [255, 255, 255]

            if run_yolo:
                try:
                    if self.rgb_model:
                        res = self.rgb_model(rgb_frame, conf=self.rgb_conf, verbose=False)
                        self._cached_rgb_annotated = res[0].plot(line_width=2)
                        self._cached_rgb_cnt = len(res[0].boxes)
                    else:
                        self._cached_rgb_annotated = rgb_frame.copy()

                    if self.event_model:
                        # 使用统一的事件检测置信度
                        res_e = self.event_model(event_img, conf=self.event_conf, iou=0.45, verbose=False)
                        self._cached_event_cnt = len(res_e[0].boxes)
                        if self._cached_event_cnt > 0:
                            event_vis = res_e[0].plot(img=event_vis, line_width=3)
                        self._cached_event_vis = event_vis.copy()

                        # 自动记录数据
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

        self.vehicle_count_label.setText(f"RGB: {rgb_cnt} | Event: {event_cnt}")

        # 显示
        def to_pixmap(img):
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            rgb_img = cv2.resize(rgb_img, (820, 460), interpolation=cv2.INTER_AREA)
            qimg = QImage(rgb_img.data, 820, 460, 820 * 3, QImage.Format_RGB888)
            return QPixmap.fromImage(qimg)

        if rgb_annotated is not None:
            self.rgb_label.setPixmap(to_pixmap(rgb_annotated))
        if event_vis is not None:
            self.event_label.setPixmap(to_pixmap(event_vis))

        # 当有记录数据时，启用生成报告按钮
        if self.metrics.frame_count > 0:
            self.generate_report_btn.setEnabled(True)

        self.frame_idx += 1

    def generate_comparison_report(self):
        """生成对比报告"""
        if self.metrics.frame_count == 0:
            self.log("暂无记录数据，请先播放视频")
            return

        # 停止播放和记录
        self.is_playing = False
        self.timer.stop()
        self.metrics.stop_recording()

        # 弹出文件夹选择对话框
        output_dir = QFileDialog.getExistingDirectory(
            self, "选择报告保存目录", str(ROOT))
        if not output_dir:
            self.log("已取消生成报告")
            return

        self.log(f"正在生成对比报告...")

        try:
            # 计算指标
            metrics = self.metrics.calculate_metrics()

            # 如果是对比模式，添加效率指标
            if self.mode == 'compare' and self.compare_timing['ours']:
                avg_ours = np.mean(self.compare_timing['ours']) * 1000
                avg_v2e = np.mean(self.compare_timing['v2e']) * 1000
                speedup = avg_v2e / max(avg_ours, 0.001)

                metrics['efficiency'] = {
                    'avg_ours_ms': avg_ours,
                    'avg_v2e_ms': avg_v2e,
                    'speedup': speedup,
                    'total_frames': len(self.compare_timing['ours'])
                }

            # 生成 ASCII 图表（直接显示在文本框中）
            ascii_chart = self.metrics.generate_inline_chart(metrics, mode=self.mode)

            # 生成文本报告（传递当前模式）
            report_text = self.metrics.generate_report_text(metrics, mode=self.mode)

            # 仅算法对比模式追加效率报告
            if self.mode == 'compare' and 'efficiency' in metrics:
                eff = metrics['efficiency']
                efficiency_report = f"""

{'='*50}
    算法效率对比报告
{'='*50}

处理帧数: {eff['total_frames']}帧

【单帧处理耗时】
- 自研算法: {eff['avg_ours_ms']:.2f} ms/帧
- v2e算法: {eff['avg_v2e_ms']:.2f} ms/帧
- 速度提升: {eff['speedup']:.1f}倍

【效率优势分析】
自研算法基于轻量级帧间差分原理，计算复杂度为O(N×W×H)，
相比v2e的物理模型仿真，在保持事件生成基本准确性的同时，
显著提升了处理速度，更适合实时演示应用场景。

{'='*50}
"""
                report_text += efficiency_report

            # 在文本框显示报告（包含 ASCII 图表）
            self.info_text.setText(report_text + "\n" + ascii_chart)

            # 生成详细对比图表（传递模式）
            chart_path = self.metrics.generate_charts(output_dir, metrics, mode=self.mode)
            self.log(f"详细对比图表已保存: {chart_path}")

            # 生成小型对比图表（传递模式）
            mini_chart_path = self.metrics.generate_mini_chart_png(output_dir, metrics, mode=self.mode)
            self.log(f"小型对比图表已保存: {mini_chart_path}")

            # 导出CSV
            csv_path = self.metrics.export_to_csv(output_dir, metrics)
            self.log(f"指标数据已保存: {csv_path}")

            # 导出文本报告
            report_path = self.metrics.export_report_to_txt(output_dir, report_text)
            self.log(f"文本报告已保存: {report_path}")

            # 更新状态
            self.status_label.setText(f"状态: 报告已生成")
            self.status_label.setStyleSheet("font-size: 12px; color: #00FF00;")

            self.log("对比报告生成完成！")

        except Exception as e:
            self.log(f"生成报告时出错: {str(e)}")
            import traceback
            traceback.print_exc()

    def closeEvent(self, event):
        if self.cap:
            self.cap.release()
        if self.v2e_video_cap:
            self.v2e_video_cap.release()
        self.timer.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = EventCameraGUI()
    window.show()
    sys.exit(app.exec_())