#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ETRAM测试集推理脚本 - 修正版 (与训练时可视化一致)
处理test_h5_2中的前2个文件，使用3通道格式与训练保持一致
"""

import h5py
import numpy as np
import cv2
from tqdm import tqdm
from pathlib import Path
import torch
from ultralytics import YOLO
import json

ROOT = Path(__file__).parent
TEST_H5_DIR = ROOT / "test_h5_2"
OUTPUT_DIR = ROOT / "test_results_fixed"
MODEL_PATH = ROOT / "runs/detect/etram_3class_v3_full/weights/best.pt"

# 强制使用GPU，如果没有CUDA则报错
device = 'cuda'
if not torch.cuda.is_available():
    raise RuntimeError("❌ CUDA不可用！此脚本必须使用GPU运行")

print(f"✅ 使用GPU: {torch.cuda.get_device_name(0)}")

# 3类目标映射
CLASS_NAMES = {
    0: "pedestrian",
    1: "vehicle",
    2: "micromobility"
}

# 颜色映射 (BGR格式)
CLASS_COLORS = {
    0: (0, 255, 0),      # 绿色 - pedestrian
    1: (0, 0, 255),      # 红色 - vehicle
    2: (255, 0, 0)       # 蓝色 - micromobility
}


def events_to_3channel(pos, neg, window, height, width):
    """
    生成3通道事件图像 - 与preprocess_etram.py训练时完全一致
    Channel 0 (R): Positive events
    Channel 1 (G): Negative events
    Channel 2 (B): Time surface (event count with Gaussian blur)
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # R通道(索引0) = 正事件 — 与 preprocess_etram.py 训练时一致
    if len(pos) > 0:
        y, x = pos['y'].astype(int), pos['x'].astype(int)
        mask = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        y, x = y[mask], x[mask]
        img[y, x, 0] = 255

    # G通道(索引1) = 负事件 — 与 preprocess_etram.py 训练时一致
    if len(neg) > 0:
        y, x = neg['y'].astype(int), neg['x'].astype(int)
        mask = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        y, x = y[mask], x[mask]
        img[y, x, 1] = 255

    # B通道(索引2) = 时间表面（事件密度）— 与 preprocess_etram.py 训练时一致
    if len(window) > 0:
        count = np.zeros((height, width), dtype=np.float32)
        y_coords = window['y'].astype(int)
        x_coords = window['x'].astype(int)
        mask = (y_coords >= 0) & (y_coords < height) & (x_coords >= 0) & (x_coords < width)
        np.add.at(count, (y_coords[mask], x_coords[mask]), 1)

        if count.max() > 0:
            count = cv2.GaussianBlur(count, (5, 5), 0)
            img[:, :, 2] = cv2.normalize(count, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return img


def process_h5_to_frames(h5_path: Path, bbox_path: Path, output_subdir: Path, model):
    """处理单个H5文件，生成可视化帧并运行检测"""

    print(f"\n{'='*60}")
    print(f"处理: {h5_path.name}")
    print(f"标注: {bbox_path.name}")
    print(f"{'='*60}")

    # 加载事件数据
    with h5py.File(h5_path, 'r') as f:
        eg = f['events']
        height, width = int(eg['height'][()]), int(eg['width'][()])

        # 读取事件
        events = np.zeros(len(eg['t']), dtype=[
            ('x', np.uint16), ('y', np.uint16),
            ('p', np.int16), ('t', np.int64)
        ])
        events['x'] = eg['x'][:]
        events['y'] = eg['y'][:]
        events['p'] = eg['p'][:]
        events['t'] = eg['t'][:]

    print(f"分辨率: {width}x{height} | 事件数: {len(events):,}")

    # 加载标注
    if bbox_path.exists():
        bboxes = np.load(bbox_path)
        print(f"标注框数: {len(bboxes)}")
    else:
        bboxes = None
        print("⚠️ 无标注文件")

    # 时间窗口参数 - 与训练时完全一致
    TIME_WINDOW_US = 25000  # 25ms (和preprocess_etram.py一致)
    MIN_EVENTS_PER_FRAME = 18  # 和preprocess_etram.py一致

    timestamps = events['t'].astype(np.float64)
    min_t, max_t = timestamps.min(), timestamps.max()
    time_bins = np.arange(min_t, max_t + TIME_WINDOW_US, TIME_WINDOW_US)

    print(f"时间范围: {min_t} - {max_t} | 帧数: {len(time_bins)-1}")

    # 采样（每4帧取1帧，加快处理）
    indices = list(range(0, len(time_bins) - 1, 4))

    frames_output = output_subdir / "frames"
    detect_output = output_subdir / "detections"
    frames_output.mkdir(parents=True, exist_ok=True)
    detect_output.mkdir(parents=True, exist_ok=True)

    results_summary = {
        "file": h5_path.name,
        "total_frames": 0,
        "detections": {0: 0, 1: 0, 2: 0}
    }

    for i in tqdm(indices, desc="处理帧"):
        t_start = time_bins[i]
        t_end = time_bins[i + 1] if i + 1 < len(time_bins) else max_t

        # 提取时间窗口内的事件
        window = events[(timestamps >= t_start) & (timestamps < t_end)]
        if len(window) < MIN_EVENTS_PER_FRAME:
            continue

        # 分离正负事件
        pos = window[window['p'] > 0]
        neg = window[window['p'] < 0]

        # 生成3通道事件图像（与训练时完全一致）
        vis_img = events_to_3channel(pos, neg, window, height, width)

        frame_idx = i // 4
        results_summary["total_frames"] += 1

        # 保存原始帧
        cv2.imwrite(str(frames_output / f"frame_{frame_idx:06d}.jpg"), vis_img)

        # 运行检测 - 使用GPU
        results = model(vis_img, conf=0.25, iou=0.45, verbose=False, device=device)

        # 绘制检测结果
        det_img = vis_img.copy()
        detections = results[0].boxes

        if len(detections) > 0:
            for box in detections:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                color = CLASS_COLORS.get(cls_id, (128, 128, 128))
                label = f"{CLASS_NAMES.get(cls_id, 'unknown')} {conf:.2f}"

                cv2.rectangle(det_img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(det_img, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                results_summary["detections"][cls_id] += 1

        # 保存检测结果帧
        cv2.imwrite(str(detect_output / f"det_{frame_idx:06d}.jpg"), det_img)

    # 保存统计信息
    with open(output_subdir / "summary.json", 'w') as f:
        json.dump(results_summary, f, indent=2)

    print(f"\n✅ 完成: {h5_path.name}")
    print(f"   处理帧数: {results_summary['total_frames']}")
    print(f"   检测统计: pedestrian={results_summary['detections'][0]}, "
          f"vehicle={results_summary['detections'][1]}, "
          f"micromobility={results_summary['detections'][2]}")

    return results_summary


def main():
    print("="*60)
    print("ETRAM测试集推理 - 修正版（与训练可视化一致）")
    print("="*60)

    if not TEST_H5_DIR.exists():
        print(f"❌ 测试集目录不存在: {TEST_H5_DIR}")
        return 1

    if not MODEL_PATH.exists():
        print(f"❌ 模型不存在: {MODEL_PATH}")
        return 1

    # 查找所有H5文件，只取前2个
    h5_files = sorted(TEST_H5_DIR.glob("*_td.h5"))[:]
    if not h5_files:
        print("❌ 未找到H5文件")
        return 1

    print(f"找到 {len(h5_files)} 个测试文件（共取前2个）")
    for f in h5_files:
        print(f"  - {f.name}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 加载模型到GPU
    print(f"\n加载模型: {MODEL_PATH.name}")
    model = YOLO(str(MODEL_PATH))
    model.to(device)
    print(f"✅ 模型已加载到GPU: {torch.cuda.get_device_name(0)}")

    all_results = []

    for h5_path in h5_files:
        stem = h5_path.name.replace("_td.h5", "").replace("_td", "")
        bbox_path = TEST_H5_DIR / f"{stem}_bbox.npy"

        output_subdir = OUTPUT_DIR / stem
        output_subdir.mkdir(parents=True, exist_ok=True)

        try:
            result = process_h5_to_frames(h5_path, bbox_path, output_subdir, model)
            all_results.append(result)
        except Exception as e:
            print(f"❌ 处理失败: {h5_path.name} - {e}")
            import traceback
            traceback.print_exc()

    # 汇总报告
    print("\n" + "="*60)
    print("测试完成汇总")
    print("="*60)

    total_ped = sum(r["detections"][0] for r in all_results)
    total_veh = sum(r["detections"][1] for r in all_results)
    total_mic = sum(r["detections"][2] for r in all_results)
    total_frames = sum(r["total_frames"] for r in all_results)

    print(f"总处理帧数: {total_frames}")
    print(f"总检测数: pedestrian={total_ped}, vehicle={total_veh}, micromobility={total_mic}")
    print(f"\n结果保存在: {OUTPUT_DIR}")
    print("  - frames/: 原始事件帧（3通道格式，与训练一致）")
    print("  - detections/: 检测结果可视化")
    print("  - summary.json: 每文件的统计信息")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
