# src/preprocess.py
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm


def events_to_voxel_grid(events_npz: str, output_dir: str, accumulation_time=0.033):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(events_npz)
    events = data['events']
    print(f"加载事件: {len(events):,} 个")

    h, w = 720, 1280
    max_t = events[:, 0].max() if len(events) > 0 else 0
    frame_count = int(max_t / accumulation_time) + 2

    print(f"生成 {frame_count} 帧（经典红青高对比模式）...")

    # 轻微持久化（只保留一点拖尾，不会破坏连续性）
    persistence = np.zeros((h, w), dtype=np.float32)

    for frame_idx in tqdm(range(frame_count)):
        t_start = frame_idx * accumulation_time
        t_end = t_start + accumulation_time

        start_idx = np.searchsorted(events[:, 0], t_start, side='left')
        end_idx = np.searchsorted(events[:, 0], t_end, side='right')
        window = events[start_idx:end_idx]

        # 基础图像
        img = np.zeros((h, w, 3), dtype=np.uint8)

        if len(window) > 0:
            pos = window[window[:, 3] > 0]
            neg = window[window[:, 3] < 0]

            if len(pos):
                y, x = pos[:, 2].astype(int), pos[:, 1].astype(int)
                persistence[y, x] = 1.0
                img[y, x] = [0, 255, 255]  # 青色 (正事件)

            if len(neg):
                y, x = neg[:, 2].astype(int), neg[:, 1].astype(int)
                persistence[y, x] = 1.0
                img[y, x] = [255, 100, 0]  # 橙红色 (负事件)

        # 轻微持久化 + JET 着色（保留你最喜欢的风格）
        persistence *= 0.85  # 轻微拖尾（0.82~0.88 可调）
        overlay = (persistence * 255).clip(0, 255).astype(np.uint8)

        colored = cv2.applyColorMap(overlay, cv2.COLORMAP_JET)

        # 融合当前帧事件（保持高对比）
        final = cv2.addWeighted(colored, 0.85, img, 0.95, 0)

        cv2.imwrite(str(output_dir / f"vis_{frame_idx:06d}.jpg"), final)

    print(f"✅ 经典红青风格生成完成 → {output_dir}")