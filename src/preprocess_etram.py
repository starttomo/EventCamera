import argparse
from collections import Counter
from pathlib import Path
import random
import sys

import cv2
import h5py
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import ETRAM_8_TO_3_MAPPING, ETRAM_CLASS_NAMES

# 8类 -> 3类映射 (与 eTraM 官方 3 类体系一致)
# 0: Pedestrian -> 0: pedestrian
# 1: Car, 3: Bus, 5: Truck, 6: Tram -> 1: vehicle
# 2: Bicycle, 4: Motorbike, 7: Wheelchair -> 2: micromobility
CLASS_MAPPING = ETRAM_8_TO_3_MAPPING

DEFAULT_ANN_DIRS = {
    "train": ROOT / "data/raw/annotations/eight_class_annotations_train",
    "val": ROOT / "data/raw/annotations/eight_class_annotations_val",
    "test": ROOT / "data/raw/annotations/eight_class_annotations_test",
}


def find_bbox_path(h5_path: Path, ann_dir: Path) -> Path | None:
    """Locate the annotation .npy file matching an eTraM *_td.h5 file."""
    stem = h5_path.name.replace("_td.h5", "").replace("_td", "")
    candidates = [stem]
    if "train_night_" in stem:
        candidates.append(stem.replace("train_night_", "train_"))
    if "val_night_" in stem:
        candidates.append(stem.replace("val_night_", "val_"))

    for base in candidates:
        for suffix in ["_bbox", "_bb", "bbox", ""]:
            candidate = ann_dir / f"{base}{suffix}.npy"
            if candidate.exists():
                return candidate
    return None


def find_closest_ann_timestamp(unique_ann_ts: np.ndarray, t_mid: float, max_delta_us: float):
    """Find the single closest annotation timestamp to window center t_mid within max_delta_us."""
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


def render_3channel_event_frame(window, height: int, width: int) -> np.ndarray:
    """
    Generate a 3-channel BGR event image aligned with model training/inference:
      ch0 (B): Positive events (0 or 255)
      ch1 (G): Negative events (0 or 255)
      ch2 (R): Gaussian-blurred normalized event density (0..255)
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    if len(window) == 0:
        return img

    y_all = np.clip(window["y"].astype(int), 0, height - 1)
    x_all = np.clip(window["x"].astype(int), 0, width - 1)
    p_all = window["p"]

    pos_mask = p_all > 0
    if pos_mask.any():
        img[y_all[pos_mask], x_all[pos_mask], 0] = 255

    neg_mask = p_all < 0
    if neg_mask.any():
        img[y_all[neg_mask], x_all[neg_mask], 1] = 255

    count = np.zeros((height, width), dtype=np.float32)
    np.add.at(count, (y_all, x_all), 1)
    if count.max() > 0:
        count = cv2.GaussianBlur(count, (5, 5), 0)
        img[:, :, 2] = cv2.normalize(count, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def build_yolo_labels(
    bboxes,
    t_col: np.ndarray,
    unique_ann_ts: np.ndarray,
    t_start: float,
    t_end: float,
    width: int,
    height: int,
    time_window_us: int,
    already_3class: bool = False,
):
    """Build deduplicated, clamped YOLO label lines for a single event window."""
    t_mid = 0.5 * (t_start + t_end)
    max_delta_us = time_window_us / 2.0 + 8000.0
    best_t = find_closest_ann_timestamp(unique_ann_ts, t_mid, max_delta_us)
    if best_t is None:
        return [], Counter()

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

    lines = []
    cls_counts = Counter()
    for idx in np.where(t_col == best_t)[0]:
        try:
            raw_cls = int(class_col[idx])
            new_cls = raw_cls if already_3class else CLASS_MAPPING.get(raw_cls, -1)
            if new_cls < 0 or new_cls not in ETRAM_CLASS_NAMES:
                continue

            x1 = float(x_col[idx])
            y1 = float(y_col[idx])
            x2 = x1 + float(w_col[idx])
            y2 = y1 + float(h_col[idx])

            # Clamp box strictly within image bounds
            x1 = max(0.0, min(float(width), x1))
            y1 = max(0.0, min(float(height), y1))
            x2 = max(0.0, min(float(width), x2))
            y2 = max(0.0, min(float(height), y2))

            bw = x2 - x1
            bh = y2 - y1
            if bw <= 1.0 or bh <= 1.0:
                continue

            cx = ((x1 + x2) * 0.5) / width
            cy = ((y1 + y2) * 0.5) / height
            nw = bw / width
            nh = bh / height
            if 0.001 < nw <= 1.0 and 0.001 < nh <= 1.0:
                lines.append(f"{new_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                cls_counts[new_cls] += 1
        except Exception:
            continue

    return lines, cls_counts


def process_one_h5(
    h5_path: Path,
    split: str,
    ann_dir: Path,
    save_images: Path,
    save_labels: Path,
    time_window_us: int = 25000,
    min_events_per_frame: int = 18,
    max_frames_per_seq: int = 600,
    sample_stride: int = 3,
    empty_keep_ratio: float = 0.05,
    already_3class: bool = False,
):
    """Process one eTraM HDF5 sequence into YOLO images and labels."""
    bbox_path = find_bbox_path(h5_path, ann_dir)
    if bbox_path is None:
        print(f"⚠️ 未找到标注: {h5_path.name} (查找目录: {ann_dir})")
        return {"saved": 0, "empty": 0, "classes": Counter()}

    print(f"✅ [{split}] 处理 {h5_path.name} (标注: {bbox_path.name})")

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

    if len(events) == 0:
        return {"saved": 0, "empty": 0, "classes": Counter()}

    bboxes = np.load(bbox_path)
    t_col = bboxes["t"] if bboxes.dtype.names else bboxes[:, 0]
    unique_ann_ts = np.unique(t_col)

    timestamps = events["t"].astype(np.float64)
    min_t, max_t = timestamps.min(), timestamps.max()
    time_bins = np.arange(min_t, max_t + time_window_us, time_window_us)

    indices = list(range(0, max(0, len(time_bins) - 1), sample_stride))
    if max_frames_per_seq > 0 and len(indices) > max_frames_per_seq:
        indices = sorted(random.sample(indices, max_frames_per_seq))

    saved = 0
    empty_saved = 0
    seq_cls_counts = Counter()

    for i in tqdm(indices, desc=f"采样 {h5_path.stem}", leave=False):
        t_start = time_bins[i]
        t_end = time_bins[i + 1] if i + 1 < len(time_bins) else max_t

        start_idx = int(np.searchsorted(timestamps, t_start, side="left"))
        end_idx = int(np.searchsorted(timestamps, t_end, side="left"))
        window = events[start_idx:end_idx]
        if len(window) < min_events_per_frame:
            continue

        label_lines, frame_cls = build_yolo_labels(
            bboxes=bboxes,
            t_col=t_col,
            unique_ann_ts=unique_ann_ts,
            t_start=t_start,
            t_end=t_end,
            width=width,
            height=height,
            time_window_us=time_window_us,
            already_3class=already_3class,
        )

        # 空标注帧仅按比例抽样保留作为背景负样本，避免大量无效全黑帧淹没训练
        if not label_lines:
            if random.random() >= empty_keep_ratio:
                continue
            empty_saved += 1

        img = render_3channel_event_frame(window, height, width)
        save_path = save_images / f"{h5_path.stem}_{i:06d}.jpg"
        label_path = save_labels / f"{h5_path.stem}_{i:06d}.txt"

        cv2.imwrite(str(save_path), img)
        with open(label_path, "w", encoding="utf-8") as f:
            if label_lines:
                f.write("\n".join(label_lines) + "\n")

        saved += 1
        seq_cls_counts.update(frame_cls)

    print(f"   完成 {h5_path.name} | 保存帧: {saved} (空背景帧: {empty_saved}) | 类别: {dict(seq_cls_counts)}")
    return {"saved": saved, "empty": empty_saved, "classes": seq_cls_counts}


def summarize_output_dataset(output_dir: Path):
    """Print dataset split, day/night balance, and per-class instance statistics."""
    print("\n" + "=" * 60)
    print("数据集汇总统计")
    print("=" * 60)
    split_totals = {}
    for split in ("train", "val"):
        img_dir = output_dir / "images" / split
        lbl_dir = output_dir / "labels" / split
        imgs = list(img_dir.glob("*.jpg"))
        lbls = list(lbl_dir.glob("*.txt"))
        day_cnt = sum(1 for p in imgs if "_day_" in p.name.lower())
        night_cnt = sum(1 for p in imgs if "_night_" in p.name.lower())
        empty_cnt = 0
        cls_cnt = Counter()
        for lpath in lbls:
            txt = lpath.read_text(encoding="utf-8").strip()
            if not txt:
                empty_cnt += 1
            else:
                for line in txt.splitlines():
                    cls_cnt[int(line.split()[0])] += 1

        split_totals[split] = len(imgs)
        named_cls = {ETRAM_CLASS_NAMES.get(k, str(k)): v for k, v in sorted(cls_cnt.items())}
        print(
            f"[{split}] 图像: {len(imgs)} (白天={day_cnt}, 夜间={night_cnt}) | "
            f"空背景帧: {empty_cnt} | 标注框: {named_cls}"
        )
        for cid, cname in ETRAM_CLASS_NAMES.items():
            if cls_cnt[cid] == 0:
                print(f"⚠️ 警告: [{split}] 类别 '{cname}' (id={cid}) 实例数为 0！")

    if split_totals.get("val", 0) > split_totals.get("train", 0) > 0:
        print(
            f"⚠️ 警告: 验证集 ({split_totals['val']}) 大于训练集 ({split_totals['train']})，"
            "建议补充更多 train_*_td.h5 分片以保证训练/验证比例合理。"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="eTraM HDF5 事件数据集预处理 (YOLO 3类)")
    parser.add_argument("--h5-root", type=Path, default=ROOT / "data/raw/h5", help="eTraM H5 根目录")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/processed/etram_3class_multi_v2",
        help="输出 YOLO 数据集目录",
    )
    parser.add_argument("--time-window-us", type=int, default=25000, help="时间切片窗口 (微秒)")
    parser.add_argument("--min-events", type=int, default=18, help="每帧最少事件数")
    parser.add_argument("--stride", type=int, default=3, help="时间窗采样步长")
    parser.add_argument("--max-frames", type=int, default=600, help="每个序列最多采样帧数 (0=不限制)")
    parser.add_argument("--empty-keep-ratio", type=float, default=0.05, help="无目标帧保留比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--already-3class", action="store_true", help="标注文件已是3类ID，无需8->3映射")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    for split in ("train", "val"):
        (args.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    all_h5 = sorted(args.h5_root.rglob("*_td.h5")) if args.h5_root.exists() else []
    if not all_h5:
        print(f"❌ 未在 {args.h5_root} 下找到 *_td.h5 文件")
        return 1

    train_files = [f for f in all_h5 if "train" in f.name.lower()]
    val_files = [f for f in all_h5 if "val" in f.name.lower()]

    print(f"🎯 发现 H5 文件: train={len(train_files)}, val={len(val_files)}")

    for split, files in [("train", train_files), ("val", val_files)]:
        if not files:
            continue
        ann_dir = DEFAULT_ANN_DIRS[split]
        save_images = args.output_dir / "images" / split
        save_labels = args.output_dir / "labels" / split
        print(f"\n开始处理 {split} 集 ({len(files)} 个文件)...")
        for h5_path in tqdm(files, desc=split):
            process_one_h5(
                h5_path=h5_path,
                split=split,
                ann_dir=ann_dir,
                save_images=save_images,
                save_labels=save_labels,
                time_window_us=args.time_window_us,
                min_events_per_frame=args.min_events,
                max_frames_per_seq=args.max_frames,
                sample_stride=args.stride,
                empty_keep_ratio=args.empty_keep_ratio,
                already_3class=args.already_3class,
            )

    summarize_output_dataset(args.output_dir)
    print(f"\n🎉 预处理完成！输出目录: {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
