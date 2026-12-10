# src/frames.py
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm


def counts_to_3ch_frame(
    pos_count: np.ndarray,
    neg_count: np.ndarray,
    min_events_per_pixel: int = 1,
    blur_ksize: int = 5,
) -> np.ndarray:
    """
    从正/负事件像素计数图生成与训练格式一致的 3 通道 BGR 图像：
      ch0 (B): 正事件二值图 (0 or 255)
      ch1 (G): 负事件二值图 (0 or 255)
      ch2 (R): 高斯模糊归一化总事件密度 (0..255)
    """
    h, w = pos_count.shape[:2]
    img = np.zeros((h, w, 3), dtype=np.uint8)

    if pos_count.size == 0 or neg_count.size == 0:
        return img

    img[pos_count >= min_events_per_pixel, 0] = 255
    img[neg_count >= min_events_per_pixel, 1] = 255

    total = (pos_count + neg_count).astype(np.float32)
    if total.max() > 0:
        if blur_ksize and blur_ksize > 0:
            ksize = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
            total = cv2.GaussianBlur(total, (ksize, ksize), 0)
        img[:, :, 2] = cv2.normalize(total, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return img


def events_to_3ch_frame(
    x: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    height: int,
    width: int,
    min_events_per_pixel: int = 1,
    blur_ksize: int = 5,
) -> np.ndarray:
    """
    从一维事件数组 (x, y, p) 生成标准 BGR 3 通道事件图像：
      ch0 (B)=正事件, ch1 (G)=负事件, ch2 (R)=高斯模糊归一化密度
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    if len(x) == 0:
        return img

    x_i = np.clip(x.astype(np.int32), 0, width - 1)
    y_i = np.clip(y.astype(np.int32), 0, height - 1)

    pos_mask = p > 0
    neg_mask = p < 0

    if min_events_per_pixel <= 1:
        if pos_mask.any():
            img[y_i[pos_mask], x_i[pos_mask], 0] = 255
        if neg_mask.any():
            img[y_i[neg_mask], x_i[neg_mask], 1] = 255

        count = np.zeros((height, width), dtype=np.float32)
        np.add.at(count, (y_i, x_i), 1)
        if count.max() > 0:
            if blur_ksize and blur_ksize > 0:
                ksize = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
                count = cv2.GaussianBlur(count, (ksize, ksize), 0)
            img[:, :, 2] = cv2.normalize(count, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return img

    pos_count = np.zeros((height, width), dtype=np.float32)
    neg_count = np.zeros((height, width), dtype=np.float32)
    if pos_mask.any():
        np.add.at(pos_count, (y_i[pos_mask], x_i[pos_mask]), 1)
    if neg_mask.any():
        np.add.at(neg_count, (y_i[neg_mask], x_i[neg_mask]), 1)

    return counts_to_3ch_frame(
        pos_count=pos_count,
        neg_count=neg_count,
        min_events_per_pixel=min_events_per_pixel,
        blur_ksize=blur_ksize,
    )


def events_to_multi_channel_frame(
    window_events,
    height=720,
    width=1280,
    use_gaussian=True,
    blur_ksize=5,
    min_events_per_pixel=1,
):
    """兼容接口：将 (N, 4) [t, x, y, p] 事件阵列转为 3 通道 BGR 图像"""
    if len(window_events) == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)

    return events_to_3ch_frame(
        x=window_events[:, 1],
        y=window_events[:, 2],
        p=window_events[:, 3],
        height=height,
        width=width,
        min_events_per_pixel=min_events_per_pixel,
        blur_ksize=blur_ksize if use_gaussian else 0,
    )


def generate_event_frames_from_npz(
    events_npz: str,
    output_dir: str,
    accumulation_time=0.025,
    height=720,
    width=1280,
):
    """从 .npz 事件文件生成多通道事件帧"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(events_npz)
    events = data["events"]
    print(f"加载事件: {len(events):,} 个 | 累积窗口: {accumulation_time * 1000:.1f}ms")

    max_t = events[:, 0].max() if len(events) > 0 else 0
    frame_count = int(max_t / accumulation_time) + 2

    for frame_idx in tqdm(range(frame_count), desc="生成多通道帧"):
        t_start = frame_idx * accumulation_time
        t_end = t_start + accumulation_time

        start_idx = np.searchsorted(events[:, 0], t_start, side="left")
        end_idx = np.searchsorted(events[:, 0], t_end, side="right")
        window = events[start_idx:end_idx]

        if len(window) < 10:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            frame = events_to_multi_channel_frame(window, height, width)

        cv2.imwrite(str(output_dir / f"multi_{frame_idx:06d}.jpg"), frame)

    print(f"✅ 多通道帧生成完成 → {output_dir}")


def generate_yolo_frames_from_v2e_txt(
    events_txt: str,
    output_dir: str,
    accumulation_time=0.030,
    height=720,
    width=1280,
    min_events_per_frame: int = 50,
    fps: float = 0.0,
    min_events_per_pixel: int = 1,
    blur_ksize: int = 5,
    apply_enhance: bool = False,
):
    """流式从 v2e events.txt 生成与训练格式一致的 3 通道 YOLO 帧（保持与视频逐帧对齐）"""
    events_txt = Path(events_txt)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not events_txt.exists():
        print(f"❌ events.txt 不存在: {events_txt}")
        return 0

    if fps and fps > 0:
        accumulation_time = 1.0 / float(fps)

    min_t, max_t = None, None
    with open(events_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                min_t = float(line.split()[0])
                break
            except Exception:
                pass

    with open(events_txt, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 1024 * 1024))
        data = f.read().decode("utf-8", errors="ignore")
        for line in reversed(data.splitlines()):
            line = line.strip()
            if line and not line.startswith("#"):
                try:
                    max_t = float(line.split()[0])
                    break
                except Exception:
                    pass

    if min_t is None or max_t is None:
        print("❌ 无法获取时间范围")
        return 0

    num_frames = int((max_t - min_t) / accumulation_time) + 1
    black_frame = np.zeros((height, width, 3), dtype=np.uint8)
    current_frame_idx = -1
    last_written_idx = -1
    current_events = []
    saved = 0

    def _flush_frame(idx: int, ev_list):
        nonlocal last_written_idx, saved
        for empty_idx in range(last_written_idx + 1, idx):
            cv2.imwrite(str(output_dir / f"yolo_{empty_idx:06d}.jpg"), black_frame)
            saved += 1

        if len(ev_list) >= min_events_per_frame:
            events_arr = np.array(ev_list, dtype=np.float32)
            frame = events_to_multi_channel_frame(
                events_arr,
                height=height,
                width=width,
                use_gaussian=blur_ksize > 0,
                blur_ksize=blur_ksize,
                min_events_per_pixel=min_events_per_pixel,
            )
            if apply_enhance:
                frame = enhance_event_frame(frame)
        else:
            frame = black_frame

        cv2.imwrite(str(output_dir / f"yolo_{idx:06d}.jpg"), frame)
        last_written_idx = idx
        saved += 1

    with open(events_txt, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="生成事件帧", unit="行"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 4:
                continue
            try:
                t = float(parts[0])
                x = int(parts[1])
                y = int(parts[2])
                p = int(parts[3])
            except Exception:
                continue

            if not (0 <= x < width and 0 <= y < height):
                continue

            frame_idx = int((t - min_t) / accumulation_time)
            if frame_idx < 0:
                continue

            if frame_idx != current_frame_idx:
                if current_frame_idx >= 0:
                    _flush_frame(current_frame_idx, current_events)
                current_events = []
                current_frame_idx = frame_idx

            current_events.append([t, x, y, 1 if p > 0 else -1])

    if current_frame_idx >= 0:
        _flush_frame(current_frame_idx, current_events)

    for tail_idx in range(last_written_idx + 1, num_frames):
        cv2.imwrite(str(output_dir / f"yolo_{tail_idx:06d}.jpg"), black_frame)
        saved += 1

    print(f"✅ 生成完成: {saved} 帧 → {output_dir}")
    return saved


def enhance_event_frame(img):
    """后处理增强：对密度通道 ch2(R) 平滑去噪，对正负事件通道 ch0(B)/ch1(G) 轻微膨胀"""
    if img is None or img.size == 0:
        return img

    img = img.copy()
    img[:, :, 2] = cv2.medianBlur(img[:, :, 2], 5)
    kernel = np.ones((3, 3), np.uint8)
    img[:, :, 0] = cv2.dilate(img[:, :, 0], kernel, iterations=1)
    img[:, :, 1] = cv2.dilate(img[:, :, 1], kernel, iterations=1)
    return img
