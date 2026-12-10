# src/preprocess.py
"""
低内存版 eTraM HDF5 事件数据集预处理脚本：
- 采用两级粗索引 + 磁盘按需切片，峰值内存 < 150 MB（即使单文件近 10 亿事件也不会 OOM）
- 自动识别 3 类标注与 8 类标注，支持同目录 *_bbox.npy 优先匹配
- 支持按序列级 train/val 自动划分，避免同序列相邻帧数据泄露
- 窗口中心最近单时间戳匹配（零重复框）+ 越界裁剪 + 空背景帧比例控制
"""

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

from src.frames import events_to_3ch_frame
from src.utils import ETRAM_8_TO_3_MAPPING, ETRAM_CLASS_NAMES

DEFAULT_ANN_DIRS = {
    "train": ROOT / "data/raw/annotations/eight_class_annotations_train",
    "val": ROOT / "data/raw/annotations/eight_class_annotations_val",
    "test": ROOT / "data/raw/annotations/eight_class_annotations_test",
}


def find_bbox_path(h5_path: Path, ann_dir: Path | None = None) -> tuple[Path | None, bool]:
    """
    优先在 HDF5 同目录查找 *_bbox.npy，其次回退到 ann_dir。
    返回: (bbox_path, is_sibling)
    """
    stem = h5_path.name.replace("_td.h5", "").replace("_td", "")
    sibling = h5_path.with_name(f"{stem}_bbox.npy")
    if sibling.exists():
        return sibling, True

    if ann_dir is None or not ann_dir.exists():
        return None, False

    candidates = [stem]
    if "train_night_" in stem:
        candidates.append(stem.replace("train_night_", "train_"))
    if "val_night_" in stem:
        candidates.append(stem.replace("val_night_", "val_"))

    for base in candidates:
        for suffix in ["_bbox", "_bb", "bbox", ""]:
            candidate = ann_dir / f"{base}{suffix}.npy"
            if candidate.exists():
                return candidate, False
    return None, False


def build_coarse_time_index(t_ds, coarse_step: int = 500_000):
    """仅抽样读取极少量时间戳建立粗粒度索引（< 50 KB 内存）"""
    n = len(t_ds)
    if n == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    coarse_idx = np.arange(0, n, coarse_step, dtype=np.int64)
    coarse_t = np.array([int(t_ds[int(i)]) for i in coarse_idx], dtype=np.int64)
    return coarse_idx, coarse_t


def _find_pos_with_cache(t_ds, coarse_idx, coarse_t, target_t: float, cache: dict) -> int:
    """结合粗索引与单块缓存，快速二分定位 target_t 的精确事件下标"""
    n = len(t_ds)
    if n == 0:
        return 0
    if target_t <= coarse_t[0]:
        lo = 0
        hi = min(n, int(coarse_idx[1]) if len(coarse_idx) > 1 else n)
    elif target_t >= coarse_t[-1]:
        lo = int(coarse_idx[-1])
        hi = n
    else:
        c_pos = int(np.searchsorted(coarse_t, target_t, side="left"))
        lo_c = max(0, c_pos - 1)
        hi_c = min(len(coarse_idx) - 1, c_pos + 1)
        lo = int(coarse_idx[lo_c])
        hi = int(coarse_idx[hi_c]) if hi_c > lo_c else n
        hi = min(n, hi + 1)

    if cache.get("lo") != lo or cache.get("hi") != hi:
        cache["lo"] = lo
        cache["hi"] = hi
        cache["arr"] = np.asarray(t_ds[lo:hi], dtype=np.int64)

    rel = int(np.searchsorted(cache["arr"], target_t, side="left"))
    return lo + rel


def find_event_slice(t_ds, coarse_idx, coarse_t, t_start: float, t_end: float, cache: dict) -> tuple[int, int]:
    """按时间窗 [t_start, t_end) 在磁盘 HDF5 中定位起止事件下标"""
    start_idx = _find_pos_with_cache(t_ds, coarse_idx, coarse_t, t_start, cache)
    end_idx = _find_pos_with_cache(t_ds, coarse_idx, coarse_t, t_end, cache)
    if end_idx < start_idx:
        end_idx = start_idx
    return start_idx, end_idx


def find_closest_ann_timestamp(unique_ann_ts: np.ndarray, t_mid: float, max_delta_us: float):
    """查找离时间窗中心 t_mid 最近的单个标注时间戳"""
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
    """为单个事件时间窗生成去重且裁剪后的 YOLO 标注行"""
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
            new_cls = raw_cls if already_3class else ETRAM_8_TO_3_MAPPING.get(raw_cls, -1)
            if new_cls < 0 or new_cls not in ETRAM_CLASS_NAMES:
                continue

            x1 = max(0.0, min(float(width), float(x_col[idx])))
            y1 = max(0.0, min(float(height), float(y_col[idx])))
            x2 = max(0.0, min(float(width), float(x_col[idx]) + float(w_col[idx])))
            y2 = max(0.0, min(float(height), float(y_col[idx]) + float(h_col[idx])))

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
    ann_dir: Path | None,
    save_images: Path,
    save_labels: Path,
    time_window_us: int = 25000,
    min_events_per_frame: int = 18,
    max_frames_per_seq: int = 450,
    sample_stride: int = 3,
    empty_keep_ratio: float = 0.05,
    force_3class: bool = False,
):
    """低内存流式处理单个 eTraM HDF5 序列"""
    bbox_path, is_sibling = find_bbox_path(h5_path, ann_dir)
    if bbox_path is None:
        print(f"⚠️ 未找到标注: {h5_path.name}")
        return {"saved": 0, "empty": 0, "classes": Counter()}

    bboxes = np.load(bbox_path)
    if len(bboxes) == 0:
        return {"saved": 0, "empty": 0, "classes": Counter()}

    t_col = bboxes["t"] if bboxes.dtype.names else bboxes[:, 0]
    cls_col = bboxes["class_id"] if bboxes.dtype.names else bboxes[:, 5]
    already_3class = force_3class or (is_sibling and int(np.max(cls_col)) <= 2)
    unique_ann_ts = np.unique(t_col)

    print(
        f"✅ [{split}] 处理 {h5_path.name} (标注: {bbox_path.name}, "
        f"{'3类直接读取' if already_3class else '8->3类映射'})"
    )

    saved = 0
    empty_saved = 0
    seq_cls_counts = Counter()

    with h5py.File(h5_path, "r") as f:
        eg = f["events"]
        t_ds = eg["t"]
        n_events = len(t_ds)
        if n_events == 0:
            return {"saved": 0, "empty": 0, "classes": Counter()}

        height, width = int(eg["height"][()]), int(eg["width"][()])
        min_t, max_t = float(t_ds[0]), float(t_ds[n_events - 1])
        coarse_idx, coarse_t = build_coarse_time_index(t_ds)

        time_bins = np.arange(min_t, max_t + time_window_us, time_window_us)
        indices = list(range(0, max(0, len(time_bins) - 1), sample_stride))
        if max_frames_per_seq > 0 and len(indices) > max_frames_per_seq:
            indices = sorted(random.sample(indices, max_frames_per_seq))

        cache = {}
        for i in tqdm(indices, desc=f"采样 {h5_path.stem}", leave=False):
            t_start = float(time_bins[i])
            t_end = float(time_bins[i + 1]) if i + 1 < len(time_bins) else max_t

            start_idx, end_idx = find_event_slice(t_ds, coarse_idx, coarse_t, t_start, t_end, cache)
            if (end_idx - start_idx) < min_events_per_frame:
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

            if not label_lines:
                if random.random() >= empty_keep_ratio:
                    continue
                empty_saved += 1

            # 仅对最终保留的帧从 HDF5 读取极小切片，彻底避免整文件读入内存
            x_win = np.asarray(eg["x"][start_idx:end_idx])
            y_win = np.asarray(eg["y"][start_idx:end_idx])
            p_win = np.asarray(eg["p"][start_idx:end_idx])

            img = events_to_3ch_frame(x_win, y_win, p_win, height, width)
            save_path = save_images / f"{h5_path.stem}_{i:06d}.jpg"
            label_path = save_labels / f"{h5_path.stem}_{i:06d}.txt"

            cv2.imwrite(str(save_path), img)
            with open(label_path, "w", encoding="utf-8") as lf:
                if label_lines:
                    lf.write("\n".join(label_lines) + "\n")

            saved += 1
            seq_cls_counts.update(frame_cls)

    print(f"   完成 {h5_path.name} | 保存帧: {saved} (空背景: {empty_saved}) | 类别: {dict(seq_cls_counts)}")
    return {"saved": saved, "empty": empty_saved, "classes": seq_cls_counts}


def split_sequences_with_class_coverage(train_files: list[Path], val_ratio: float, seed: int):
    """
    当只有训练分片、无独立 val_* 分片时，按序列级划分 train/val，
    并优先确保验证集覆盖全部 3 个类别（包括稀缺的 micromobility）。
    """
    n_val = max(1, int(round(len(train_files) * val_ratio)))
    if len(train_files) <= 1 or val_ratio <= 0:
        return train_files, []

    rng = random.Random(seed)
    candidates = list(train_files)

    # 统计每个序列的类别分布
    seq_has_micro = {}
    for h5_path in candidates:
        bp, is_sib = find_bbox_path(h5_path, DEFAULT_ANN_DIRS["train"])
        has_micro = False
        if bp is not None:
            arr = np.load(bp)
            cls_col = arr["class_id"] if arr.dtype.names else arr[:, 5]
            if is_sib and int(np.max(cls_col)) <= 2:
                has_micro = bool(np.any(cls_col == 2))
            else:
                has_micro = bool(np.any(np.isin(cls_col, [2, 4, 7])))
        seq_has_micro[h5_path] = has_micro

    micro_seqs = [p for p in candidates if seq_has_micro[p]]
    other_seqs = [p for p in candidates if not seq_has_micro[p]]
    rng.shuffle(micro_seqs)
    rng.shuffle(other_seqs)

    # 验证集至少保证包含一部分含 micromobility 的序列，同时按比例均匀抽样
    n_val_micro = min(len(micro_seqs) // 4 + (1 if micro_seqs else 0), n_val)
    val_seqs = micro_seqs[:n_val_micro]
    pool_rest = micro_seqs[n_val_micro:] + other_seqs
    rng.shuffle(pool_rest)
    need_more = n_val - len(val_seqs)
    val_seqs.extend(pool_rest[:need_more])
    val_set = set(val_seqs)

    final_train = sorted([p for p in candidates if p not in val_set])
    final_val = sorted(val_seqs)
    return final_train, final_val


def summarize_output_dataset(output_dir: Path):
    """打印划分后的数据集图像数、昼夜比例与各类别实例统计"""
    print("\n" + "=" * 64)
    print("数据集汇总统计")
    print("=" * 64)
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
        print(f"⚠️ 警告: 验证集 ({split_totals['val']}) 大于训练集 ({split_totals['train']})")


def parse_args():
    parser = argparse.ArgumentParser(description="低内存 eTraM HDF5 预处理脚本 (YOLO 3类)")
    parser.add_argument("--h5-root", type=Path, default=ROOT / "train_h5_2", help="eTraM H5 目录")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/processed/etram_3class_v3",
        help="输出 YOLO 数据集目录",
    )
    parser.add_argument("--time-window-us", type=int, default=25000, help="时间切片窗口 (微秒)")
    parser.add_argument("--min-events", type=int, default=18, help="每帧最少事件数")
    parser.add_argument("--stride", type=int, default=3, help="时间窗采样步长")
    parser.add_argument("--max-frames", type=int, default=450, help="每个序列最多采样帧数 (0=不限制)")
    parser.add_argument("--empty-keep-ratio", type=float, default=0.05, help="无目标帧保留比例")
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="无显式 val_* H5 文件时按序列划分验证集的比例 (0=不拆分)",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--already-3class", action="store_true", help="强制按 3 类标注直接读取")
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

    train_files = [f for f in all_h5 if "val" not in f.name.lower()]
    val_files = [f for f in all_h5 if "val" in f.name.lower()]

    if not val_files and args.val_ratio > 0 and len(train_files) > 1:
        train_files, val_files = split_sequences_with_class_coverage(
            train_files, val_ratio=args.val_ratio, seed=args.seed
        )
        print(
            f"📌 按序列级 {len(train_files)}:{len(val_files)} 自动划分 train/val "
            f"(val_ratio={args.val_ratio}):"
        )
        print("   val 序列:", ", ".join(p.stem.replace("_td", "") for p in val_files))

    print(f"🎯 待处理 H5 文件: train={len(train_files)}, val={len(val_files)}")

    for split, files in [("train", train_files), ("val", val_files)]:
        if not files:
            continue
        ann_dir = DEFAULT_ANN_DIRS.get(split)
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
                force_3class=args.already_3class,
            )

    summarize_output_dataset(args.output_dir)
    print(f"\n🎉 预处理完成！输出目录: {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
