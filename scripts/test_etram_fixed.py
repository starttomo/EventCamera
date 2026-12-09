#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eTraM 测试集真值评测与推理脚本
- 使用与训练完全一致的 BGR 3 通道事件帧 (ch0=正事件, ch1=负事件, ch2=高斯密度)
- 基于 *_bbox.npy 真值计算 mAP@0.5, mAP@0.5:0.95, 各类别 AP, Precision, Recall, F1 及推理 FPS
- 输出 eval_summary.json 与 eval_report.txt
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import cv2
import h5py
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import ETRAM_8_TO_3_MAPPING, ETRAM_CLASS_NAMES, get_event_model_path

CLASS_NAMES = ETRAM_CLASS_NAMES
CLASS_COLORS = {
    0: (0, 255, 0),    # 绿色 - pedestrian
    1: (0, 0, 255),    # 红色 - vehicle
    2: (255, 0, 0),    # 蓝色 - micromobility
}


def events_to_3channel(pos, neg, window, height, width):
    """
    生成 3 通道 BGR 事件图像（与 preprocess_etram.py 训练时完全一致）：
      ch0 (B): 正事件 (0 or 255)
      ch1 (G): 负事件 (0 or 255)
      ch2 (R): 高斯模糊归一化事件密度 (0..255)
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)

    if len(pos) > 0:
        y = np.clip(pos["y"].astype(int), 0, height - 1)
        x = np.clip(pos["x"].astype(int), 0, width - 1)
        img[y, x, 0] = 255

    if len(neg) > 0:
        y = np.clip(neg["y"].astype(int), 0, height - 1)
        x = np.clip(neg["x"].astype(int), 0, width - 1)
        img[y, x, 1] = 255

    if len(window) > 0:
        count = np.zeros((height, width), dtype=np.float32)
        y_coords = np.clip(window["y"].astype(int), 0, height - 1)
        x_coords = np.clip(window["x"].astype(int), 0, width - 1)
        np.add.at(count, (y_coords, x_coords), 1)

        if count.max() > 0:
            count = cv2.GaussianBlur(count, (5, 5), 0)
            img[:, :, 2] = cv2.normalize(count, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return img


def find_closest_ann_timestamp(unique_ann_ts: np.ndarray, t_mid: float, max_delta_us: float):
    """匹配离时间窗中心 t_mid 最近的单个标注时间戳"""
    if len(unique_ann_ts) == 0:
        return None
    pos = int(np.searchsorted(unique_ann_ts, t_mid))
    candidates = []
    if pos < len(unique_ann_ts):
        candidates.append(unique_ann_ts[pos])
    if pos > 0:
        candidates.append(unique_ann_ts[pos - 1])
    best_t = min(candidates, key=lambda ts: abs(float(ts) - t_mid))
    if abs(float(best_t) - t_mid) <= max_delta_us:
        return best_t
    return None


def extract_gt_boxes_for_window(
    bboxes,
    t_col: np.ndarray,
    unique_ann_ts: np.ndarray,
    t_start: float,
    t_end: float,
    width: int,
    height: int,
    time_window_us: int,
    already_3class: bool,
):
    """提取当前时间窗内的真值框 {cls_id: [(x1,y1,x2,y2), ...]}"""
    t_mid = 0.5 * (t_start + t_end)
    max_delta_us = time_window_us / 2.0 + 8000.0
    best_t = find_closest_ann_timestamp(unique_ann_ts, t_mid, max_delta_us)

    gt_by_cls = defaultdict(list)
    if best_t is None:
        return gt_by_cls

    if bboxes.dtype.names:
        x_col = bboxes["x"]
        y_col = bboxes["y"]
        w_col = bboxes["w"]
        h_col = bboxes["h"]
        class_col = bboxes["class_id"]
    else:
        x_col, y_col, w_col, h_col, class_col = (
            bboxes[:, 1], bboxes[:, 2], bboxes[:, 3], bboxes[:, 4], bboxes[:, 5]
        )

    for idx in np.where(t_col == best_t)[0]:
        raw_cls = int(class_col[idx])
        cls_id = raw_cls if already_3class else ETRAM_8_TO_3_MAPPING.get(raw_cls, -1)
        if cls_id not in CLASS_NAMES:
            continue

        x1 = max(0.0, min(float(width), float(x_col[idx])))
        y1 = max(0.0, min(float(height), float(y_col[idx])))
        x2 = max(0.0, min(float(width), float(x_col[idx]) + float(w_col[idx])))
        y2 = max(0.0, min(float(height), float(y_col[idx]) + float(h_col[idx])))

        if (x2 - x1) > 1.0 and (y2 - y1) > 1.0:
            gt_by_cls[cls_id].append([x1, y1, x2, y2])

    return gt_by_cls


def compute_iou_matrix(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """计算 pred_boxes (M,4) 与 gt_boxes (N,4) 的 IoU 矩阵 (M,N)"""
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)

    px1, py1, px2, py2 = pred_boxes[:, 0:1], pred_boxes[:, 1:2], pred_boxes[:, 2:3], pred_boxes[:, 3:4]
    gx1, gy1, gx2, gy2 = gt_boxes[:, 0], gt_boxes[:, 1], gt_boxes[:, 2], gt_boxes[:, 3]

    ix1 = np.maximum(px1, gx1)
    iy1 = np.maximum(py1, gy1)
    ix2 = np.minimum(px2, gx2)
    iy2 = np.minimum(py2, gy2)

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    p_area = np.maximum(0.0, px2 - px1) * np.maximum(0.0, py2 - py1)
    g_area = np.maximum(0.0, gx2 - gx1) * np.maximum(0.0, gy2 - gy1)
    union = np.maximum(p_area + g_area - inter, 1e-9)
    return inter / union


def compute_coco_101_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    """COCO 101-point 插值 AP"""
    if len(rec) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    recall_points = np.linspace(0.0, 1.0, 101)
    ap_vals = []
    for r in recall_points:
        idxs = np.where(mrec >= r)[0]
        ap_vals.append(float(mpre[idxs[0]]) if len(idxs) > 0 else 0.0)
    return float(np.mean(ap_vals))


def evaluate_class_metrics(preds, gt_by_frame, conf_threshold: float):
    """计算单个类别的 AP@0.5, AP@0.5:0.95 及给定置信度下的 Precision/Recall/F1"""
    n_gt = sum(len(boxes) for boxes in gt_by_frame.values())
    if n_gt == 0:
        return {
            "gt_count": 0,
            "pred_count_at_conf": sum(1 for p in preds if p[0] >= conf_threshold),
            "ap50": None,
            "ap50_95": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    preds_sorted = sorted(preds, key=lambda x: x[0], reverse=True)
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    aps = []

    tp_50_at_conf = 0
    fp_50_at_conf = 0

    for thr in iou_thresholds:
        matched = {fk: np.zeros(len(boxes), dtype=bool) for fk, boxes in gt_by_frame.items()}
        tp = np.zeros(len(preds_sorted), dtype=np.float32)
        fp = np.zeros(len(preds_sorted), dtype=np.float32)

        for i, (conf, fk, box) in enumerate(preds_sorted):
            gt_boxes = gt_by_frame.get(fk)
            if gt_boxes is None or len(gt_boxes) == 0:
                fp[i] = 1.0
                continue
            ious = compute_iou_matrix(np.asarray([box], dtype=np.float32), gt_boxes)[0]
            best_gt = int(np.argmax(ious))
            if ious[best_gt] >= thr and not matched[fk][best_gt]:
                matched[fk][best_gt] = True
                tp[i] = 1.0
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec = tp_cum / max(n_gt, 1)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        aps.append(compute_coco_101_ap(rec, prec))

        if abs(thr - 0.50) < 1e-6:
            keep = np.array([p[0] >= conf_threshold for p in preds_sorted], dtype=bool)
            tp_50_at_conf = int(tp[keep].sum()) if keep.any() else 0
            fp_50_at_conf = int(fp[keep].sum()) if keep.any() else 0

    prec_c = tp_50_at_conf / max(tp_50_at_conf + fp_50_at_conf, 1) if (tp_50_at_conf + fp_50_at_conf) > 0 else 0.0
    rec_c = tp_50_at_conf / n_gt
    f1_c = (2 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0

    return {
        "gt_count": int(n_gt),
        "pred_count_at_conf": int(tp_50_at_conf + fp_50_at_conf),
        "tp_at_conf": tp_50_at_conf,
        "fp_at_conf": fp_50_at_conf,
        "ap50": float(aps[0]),
        "ap50_95": float(np.mean(aps)),
        "precision": float(prec_c),
        "recall": float(rec_c),
        "f1": float(f1_c),
    }


def evaluate_h5_file(
    h5_path: Path,
    bbox_path: Path,
    model,
    device: str,
    conf_vis: float,
    map_conf: float,
    iou_nms: float,
    stride: int,
    max_frames: int,
    save_vis: bool,
    output_subdir: Path,
    global_preds: dict,
    global_gts: dict,
):
    """处理单个 H5 文件，收集预测与真值框并统计延迟"""
    with h5py.File(h5_path, "r") as f:
        eg = f["events"]
        height, width = int(eg["height"][()]), int(eg["width"][()])
        events = np.zeros(
            len(eg["t"]),
            dtype=[("x", np.uint16), ("y", np.uint16), ("p", np.int16), ("t", np.int64)],
        )
        events["x"] = eg["x"][:]
        events["y"] = eg["y"][:]
        events["p"] = eg["p"][:]
        events["t"] = eg["t"][:]

    has_gt = bbox_path.exists()
    bboxes = np.load(bbox_path) if has_gt else None
    if has_gt and len(bboxes) > 0:
        t_col = bboxes["t"] if bboxes.dtype.names else bboxes[:, 0]
        cls_col = bboxes["class_id"] if bboxes.dtype.names else bboxes[:, 5]
        already_3class = int(np.max(cls_col)) <= 2
        unique_ann_ts = np.unique(t_col)
        ann_t_min, ann_t_max = float(unique_ann_ts[0]), float(unique_ann_ts[-1])
    else:
        t_col, unique_ann_ts, already_3class = np.array([]), np.array([]), True
        ann_t_min, ann_t_max = 0.0, -1.0

    time_window_us = 25000
    min_events_per_frame = 18

    timestamps = events["t"].astype(np.float64)
    min_t, max_t = timestamps.min(), timestamps.max()
    time_bins = np.arange(min_t, max_t + time_window_us, time_window_us)

    indices = list(range(0, max(0, len(time_bins) - 1), stride))
    if max_frames > 0:
        indices = indices[:max_frames]

    if save_vis:
        frames_output = output_subdir / "frames"
        detect_output = output_subdir / "detections"
        frames_output.mkdir(parents=True, exist_ok=True)
        detect_output.mkdir(parents=True, exist_ok=True)

    file_stats = {
        "file": h5_path.name,
        "resolution": f"{width}x{height}",
        "total_events": int(len(events)),
        "evaluated_frames": 0,
        "gt_frames": 0,
        "detections_at_conf": {0: 0, 1: 0, 2: 0},
        "inference_times_s": [],
    }

    for i in tqdm(indices, desc=f"评测 {h5_path.stem}", leave=False):
        t_start = time_bins[i]
        t_end = time_bins[i + 1] if i + 1 < len(time_bins) else max_t
        t_mid = 0.5 * (t_start + t_end)

        start_idx = int(np.searchsorted(timestamps, t_start, side="left"))
        end_idx = int(np.searchsorted(timestamps, t_end, side="left"))
        window = events[start_idx:end_idx]
        if len(window) < min_events_per_frame:
            continue

        pos = window[window["p"] > 0]
        neg = window[window["p"] < 0]
        vis_img = events_to_3channel(pos, neg, window, height, width)

        t0 = time.perf_counter()
        results = model(vis_img, conf=map_conf, iou=iou_nms, verbose=False, device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        file_stats["inference_times_s"].append(time.perf_counter() - t0)
        file_stats["evaluated_frames"] += 1

        frame_key = f"{h5_path.stem}_{i:06d}"
        in_ann_range = has_gt and (ann_t_min - 20500.0 <= t_mid <= ann_t_max + 20500.0)

        if in_ann_range:
            file_stats["gt_frames"] += 1
            gt_by_cls = extract_gt_boxes_for_window(
                bboxes, t_col, unique_ann_ts, t_start, t_end, width, height, time_window_us, already_3class
            )
            for cid, boxes in gt_by_cls.items():
                if boxes:
                    global_gts[cid][frame_key] = np.asarray(boxes, dtype=np.float32)

        det_img = vis_img.copy() if save_vis else None
        detections = results[0].boxes
        if detections is not None and len(detections) > 0:
            xyxy_all = detections.xyxy.cpu().numpy()
            cls_all = detections.cls.cpu().numpy().astype(int)
            conf_all = detections.conf.cpu().numpy()

            for box_xyxy, cid, conf in zip(xyxy_all, cls_all, conf_all):
                if cid not in CLASS_NAMES:
                    continue
                if in_ann_range:
                    global_preds[cid].append((float(conf), frame_key, box_xyxy.tolist()))
                if conf >= conf_vis:
                    file_stats["detections_at_conf"][cid] += 1
                    if save_vis:
                        x1, y1, x2, y2 = map(int, box_xyxy)
                        color = CLASS_COLORS.get(cid, (128, 128, 128))
                        label = f"{CLASS_NAMES[cid]} {conf:.2f}"
                        cv2.rectangle(det_img, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(
                            det_img, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                        )

        if save_vis:
            frame_idx = i // stride
            cv2.imwrite(str(frames_output / f"frame_{frame_idx:06d}.jpg"), vis_img)
            cv2.imwrite(str(detect_output / f"det_{frame_idx:06d}.jpg"), det_img)

    return file_stats


def parse_args():
    parser = argparse.ArgumentParser(description="eTraM 测试集真值 mAP / P / R / F1 / FPS 评测脚本")
    parser.add_argument("--model", type=Path, default=None, help="YOLO 权重路径 (默认自动查找 best.pt)")
    parser.add_argument("--h5-dir", type=Path, default=ROOT / "test_h5_2", help="测试集 H5 与标注目录")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "test_results_fixed", help="评测输出目录")
    parser.add_argument("--conf", type=float, default=0.25, help="Precision/Recall/F1 统计置信度阈值")
    parser.add_argument("--map-conf", type=float, default=0.001, help="用于计算完整 PR 曲线和 mAP 的最低置信度")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--stride", type=int, default=4, help="时间窗采样步长")
    parser.add_argument("--max-files", type=int, default=0, help="最多评测多少个 H5 文件 (0=全部)")
    parser.add_argument("--max-frames", type=int, default=0, help="每个文件最多评测多少帧 (0=全部)")
    parser.add_argument("--save-vis", action="store_true", help="是否保存原始帧与检测结果图")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 64)
    print("eTraM 测试集真值评测 (mAP / Precision / Recall / F1 / FPS)")
    print("=" * 64)

    if not args.h5_dir.exists():
        print(f"❌ 测试集目录不存在: {args.h5_dir}")
        return 1

    model_path = args.model or get_event_model_path()
    if model_path is None or not Path(model_path).exists():
        print("❌ 未找到可用的事件检测模型权重 (请通过 --model 指定)")
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"✅ 使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ CUDA 不可用，退回 CPU 运行（评测速度较慢）")

    h5_files = sorted(args.h5_dir.glob("*_td.h5"))
    if not h5_files:
        print(f"❌ 在 {args.h5_dir} 下未找到 *_td.h5 文件")
        return 1

    if args.max_files > 0:
        h5_files = h5_files[: args.max_files]

    print(f"📁 待评测文件数: {len(h5_files)}")
    print(f"🧠 模型权重: {model_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))
    model.to(device)

    global_preds = {cid: [] for cid in CLASS_NAMES}
    global_gts = {cid: {} for cid in CLASS_NAMES}
    per_file_stats = []

    for h5_path in h5_files:
        stem = h5_path.name.replace("_td.h5", "").replace("_td", "")
        bbox_path = args.h5_dir / f"{stem}_bbox.npy"
        if not bbox_path.exists():
            alt_bbox = ROOT / "data/raw/annotations/eight_class_annotations_test" / f"{stem}_bbox.npy"
            if alt_bbox.exists():
                bbox_path = alt_bbox

        subdir = args.output_dir / stem
        stats = evaluate_h5_file(
            h5_path=h5_path,
            bbox_path=bbox_path,
            model=model,
            device=device,
            conf_vis=args.conf,
            map_conf=args.map_conf,
            iou_nms=args.iou,
            stride=args.stride,
            max_frames=args.max_frames,
            save_vis=args.save_vis,
            output_subdir=subdir,
            global_preds=global_preds,
            global_gts=global_gts,
        )
        per_file_stats.append(stats)

    # 汇总各类别与总体指标
    class_metrics = {}
    valid_ap50 = []
    valid_ap50_95 = []
    total_gt = 0
    total_tp = 0
    total_fp = 0

    for cid, cname in CLASS_NAMES.items():
        cm = evaluate_class_metrics(global_preds[cid], global_gts[cid], conf_threshold=args.conf)
        class_metrics[cname] = cm
        total_gt += cm["gt_count"]
        if cm["ap50"] is not None:
            valid_ap50.append(cm["ap50"])
            valid_ap50_95.append(cm["ap50_95"])
            total_tp += cm["tp_at_conf"]
            total_fp += cm["fp_at_conf"]

    overall_map50 = float(np.mean(valid_ap50)) if valid_ap50 else 0.0
    overall_map50_95 = float(np.mean(valid_ap50_95)) if valid_ap50_95 else 0.0
    overall_prec = total_tp / max(total_tp + total_fp, 1) if (total_tp + total_fp) > 0 else 0.0
    overall_rec = total_tp / max(total_gt, 1) if total_gt > 0 else 0.0
    overall_f1 = (
        2 * overall_prec * overall_rec / (overall_prec + overall_rec)
        if (overall_prec + overall_rec) > 0
        else 0.0
    )

    all_latencies = [t for s in per_file_stats for t in s["inference_times_s"]]
    avg_latency_ms = float(np.mean(all_latencies)) * 1000.0 if all_latencies else 0.0
    fps = 1000.0 / max(avg_latency_ms, 1e-6) if avg_latency_ms > 0 else 0.0

    total_frames = sum(s["evaluated_frames"] for s in per_file_stats)
    total_gt_frames = sum(s["gt_frames"] for s in per_file_stats)

    summary = {
        "model": str(model_path),
        "device": device,
        "conf_threshold": args.conf,
        "map_conf_threshold": args.map_conf,
        "iou_nms": args.iou,
        "stride": args.stride,
        "evaluated_files": len(per_file_stats),
        "evaluated_frames": total_frames,
        "gt_aligned_frames": total_gt_frames,
        "overall": {
            "gt_boxes": total_gt,
            "mAP50": overall_map50,
            "mAP50_95": overall_map50_95,
            "precision_at_conf": overall_prec,
            "recall_at_conf": overall_rec,
            "f1_at_conf": overall_f1,
            "avg_inference_ms": avg_latency_ms,
            "fps": fps,
        },
        "per_class": class_metrics,
        "files": [
            {k: v for k, v in s.items() if k != "inference_times_s"}
            for s in per_file_stats
        ],
    }

    summary_path = args.output_dir / "eval_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    lines = [
        "=" * 72,
        "eTraM 测试集真值评测报告",
        "=" * 72,
        f"模型权重: {model_path}",
        f"运行设备: {device} | 评测文件数: {len(per_file_stats)} | 有效推理帧: {total_frames} (真值对齐帧: {total_gt_frames})",
        f"参数设置: conf={args.conf} (P/R/F1), map_conf={args.map_conf}, NMS_IoU={args.iou}, stride={args.stride}",
        "",
        f"【总体指标】 (基于 {len(valid_ap50)} 个有真值框的类别)",
        f"  mAP@0.5     : {overall_map50:.4f}",
        f"  mAP@0.5:0.95: {overall_map50_95:.4f}",
        f"  Precision   : {overall_prec:.4f}",
        f"  Recall      : {overall_rec:.4f}",
        f"  F1-Score    : {overall_f1:.4f}",
        f"  推理速度    : {avg_latency_ms:.2f} ms/帧 ({fps:.1f} FPS)",
        "",
        "【各类别指标】",
        "| Class | GT Boxes | Pred@conf | AP@0.5 | AP@0.5:0.95 | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for cname, cm in class_metrics.items():
        if cm["gt_count"] == 0:
            lines.append(f"| {cname} | 0 | {cm['pred_count_at_conf']} | N/A | N/A | N/A | N/A | N/A |")
        else:
            lines.append(
                f"| {cname} | {cm['gt_count']} | {cm['pred_count_at_conf']} | "
                f"{cm['ap50']:.4f} | {cm['ap50_95']:.4f} | "
                f"{cm['precision']:.4f} | {cm['recall']:.4f} | {cm['f1']:.4f} |"
            )
    lines.append("=" * 72)

    report_text = "\n".join(lines) + "\n"
    report_path = args.output_dir / "eval_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"📄 评测 JSON 已保存: {summary_path}")
    print(f"📄 评测报告已保存: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
