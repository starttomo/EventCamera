import h5py
import numpy as np
import cv2
from tqdm import tqdm
from pathlib import Path
import random

ROOT = Path(__file__).parent.parent

# ====================== 3类映射 ======================
CLASS_MAPPING = {
    0: 0,  # Pedestrian
    1: 1,  # Car
    2: 1,  # Bicycle
    3: 1,  # Bus
    4: 1,  # Motorbike
    5: 1,  # Truck
    6: 1,  # Tram
    7: 2,  # Wheelchair
}

# ====================== 路径配置 ======================
ANN_DIRS = {
    "train": ROOT / "data/raw/annotations/eight_class_annotations_train",
    "val": ROOT / "data/raw/annotations/eight_class_annotations_val"
}

H5_DIRS = [
    ROOT / "data/raw/h5/train_h5_6",
    ROOT / "data/raw/h5/val_h5_1",
    ROOT / "data/raw/h5/val_h5_2"
]

# 新目录（多通道升级版）
SAVE_IMAGES_TRAIN = ROOT / "data/processed/etram_3class_multi_v2/images/train"
SAVE_LABELS_TRAIN = ROOT / "data/processed/etram_3class_multi_v2/labels/train"
SAVE_IMAGES_VAL = ROOT / "data/processed/etram_3class_multi_v2/images/val"
SAVE_LABELS_VAL = ROOT / "data/processed/etram_3class_multi_v2/labels/val"

for p in [SAVE_IMAGES_TRAIN, SAVE_LABELS_TRAIN, SAVE_IMAGES_VAL, SAVE_LABELS_VAL]:
    p.mkdir(parents=True, exist_ok=True)

# 参数优化
TIME_WINDOW_US = 25000          # 稍增加窗口
MIN_EVENTS_PER_FRAME = 18
MAX_FRAMES_PER_SEQUENCE = 600
SAMPLE_STRIDE = 3


def process_one_h5(h5_path: Path):
    stem = h5_path.name.replace("_td.h5", "").replace("_td", "")
    is_train = "train" in h5_path.name.lower()

    ann_dir = ANN_DIRS["train"] if is_train else ANN_DIRS["val"]
    save_images = SAVE_IMAGES_TRAIN if is_train else SAVE_IMAGES_VAL
    save_labels = SAVE_LABELS_TRAIN if is_train else SAVE_LABELS_VAL

    # 标注匹配
    bbox_path = None
    for suffix in ["", "_bbox", "_bb", "bbox"]:
        candidate = ann_dir / f"{stem}{suffix}.npy"
        if candidate.exists():
            bbox_path = candidate
            break
        if "train_night" in stem:
            simple_name = stem.replace("train_night_", "train_")
            candidate = ann_dir / f"{simple_name}{suffix}.npy"
            if candidate.exists():
                bbox_path = candidate
                break

    if not bbox_path:
        print(f"⚠️ 未找到标注: {stem}")
        return

    print(f"✅ 处理 {h5_path.name}")

    with h5py.File(h5_path, 'r') as f:
        eg = f['events']
        height, width = int(eg['height'][()]), int(eg['width'][()])
        events = np.zeros(len(eg['t']), dtype=[('x', np.uint16), ('y', np.uint16), ('p', np.int16), ('t', np.int64)])
        events['x'] = eg['x'][:]
        events['y'] = eg['y'][:]
        events['p'] = eg['p'][:]
        events['t'] = eg['t'][:]

    bboxes = np.load(bbox_path)
    timestamps = events['t'].astype(np.float64)
    min_t, max_t = timestamps.min(), timestamps.max()
    time_bins = np.arange(min_t, max_t + TIME_WINDOW_US, TIME_WINDOW_US)

    indices = list(range(0, len(time_bins) - 1, SAMPLE_STRIDE))
    if len(indices) > MAX_FRAMES_PER_SEQUENCE:
        indices = random.sample(indices, MAX_FRAMES_PER_SEQUENCE)
    indices.sort()

    saved = 0
    for i in tqdm(indices, desc=f"采样 {h5_path.stem}", leave=False):
        t_start = time_bins[i]
        t_end = time_bins[i + 1] if i + 1 < len(time_bins) else max_t

        window = events[(timestamps >= t_start) & (timestamps < t_end)]
        if len(window) < MIN_EVENTS_PER_FRAME:
            continue

        pos = window[window['p'] > 0]
        neg = window[window['p'] < 0]

        # ====================== 升级版 3通道 ======================
        img = np.zeros((height, width, 3), dtype=np.uint8)

        if len(pos):
            y, x = pos['y'].astype(int), pos['x'].astype(int)
            img[y, x, 0] = 255                    # R = Positive

        if len(neg):
            y, x = neg['y'].astype(int), neg['x'].astype(int)
            img[y, x, 1] = 255                    # G = Negative

        # B通道 = 时间表面 + 强度（带衰减）
        count = np.zeros((height, width), dtype=np.float32)
        np.add.at(count, (window['y'].astype(int), window['x'].astype(int)), 1)
        count = cv2.GaussianBlur(count, (5, 5), 0)
        img[:, :, 2] = cv2.normalize(count, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        save_path = save_images / f"{h5_path.stem}_{i:06d}.jpg"
        cv2.imwrite(str(save_path), img)

        # Label 处理（保持不变）
        label_path = save_labels / f"{h5_path.stem}_{i:06d}.txt"
        written = 0
        with open(label_path, 'w') as f:
            if bboxes.dtype.names:
                t_col = bboxes['t']
                x_col = bboxes['x']; y_col = bboxes['y']
                w_col = bboxes['w']; h_col = bboxes['h']
                class_col = bboxes['class_id']
            else:
                t_col = bboxes[:, 0]
                x_col, y_col, w_col, h_col, class_col = bboxes[:,1], bboxes[:,2], bboxes[:,3], bboxes[:,4], bboxes[:,5]

            bbox_mask = (t_col >= t_start - 8000) & (t_col <= t_end + 8000)
            for idx in np.where(bbox_mask)[0]:
                try:
                    class_id = int(class_col[idx])
                    new_class_id = CLASS_MAPPING.get(class_id, -1)
                    if new_class_id >= 0:
                        x, y, w, h = float(x_col[idx]), float(y_col[idx]), float(w_col[idx]), float(h_col[idx])
                        cx = (x + w / 2) / width
                        cy = (y + h / 2) / height
                        nw = w / width
                        nh = h / height
                        if 0.001 < nw < 1.1 and 0.001 < nh < 1.1:
                            f.write(f"{new_class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
                            written += 1
                except:
                    continue

        if written > 0:
            saved += 1

    print(f"✅ {h5_path.name} 完成 | 保存帧: {saved}\n")


if __name__ == "__main__":
    all_h5 = []
    for d in H5_DIRS:
        if d.exists():
            files = list(d.glob("*_td.h5"))
            all_h5.extend(files)
            print(f"📁 {d.name}: {len(files)} 个文件")

    # 分离train和val
    train_files = [f for f in all_h5 if "train" in f.name.lower()]
    val_files = [f for f in all_h5 if "val" in f.name.lower()]

    print(f"\n🎯 总训练文件: {len(train_files)} 个")
    print(f"🎯 总验证文件: {len(val_files)} 个")

    # 处理全部train文件
    print("\n" + "="*60)
    print("开始处理训练集...")
    print("="*60)
    for h5_path in tqdm(train_files, desc="训练集"):
        process_one_h5(h5_path)

    # 处理全部val文件
    print("\n" + "="*60)
    print("开始处理验证集...")
    print("="*60)
    for h5_path in tqdm(val_files, desc="验证集"):
        process_one_h5(h5_path)

    print("\n🎉 全部预处理完成！目录: etram_3class_multi_v2")