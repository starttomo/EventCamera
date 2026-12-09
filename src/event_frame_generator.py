# src/event_frame_generator.py
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

def events_to_multi_channel_frame(window_events, height=720, width=1280,
                                  use_gaussian=True, blur_ksize=5,
                                  min_events_per_pixel=1):
    """
    多通道事件帧生成
    返回 3通道图像 (H, W, 3)：R=Pos, G=Neg, B=Event Density
    min_events_per_pixel: 像素最少事件数才设为255，过滤v2e噪声
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)

    if len(window_events) == 0:
        return img

    y_all = window_events[:, 2].astype(int)
    x_all = window_events[:, 1].astype(int)
    np.clip(y_all, 0, height-1, out=y_all)
    np.clip(x_all, 0, width-1, out=x_all)

    # R通道 = 正事件密度（累积计数，阈值过滤噪声）
    pos_mask = window_events[:, 3] > 0
    if pos_mask.any():
        pos_count = np.zeros((height, width), dtype=np.float32)
        np.add.at(pos_count, (y_all[pos_mask], x_all[pos_mask]), 1)
        img[pos_count >= min_events_per_pixel, 0] = 255

    # G通道 = 负事件密度
    neg_mask = window_events[:, 3] < 0
    if neg_mask.any():
        neg_count = np.zeros((height, width), dtype=np.float32)
        np.add.at(neg_count, (y_all[neg_mask], x_all[neg_mask]), 1)
        img[neg_count >= min_events_per_pixel, 1] = 255

    # B通道 = 总事件密度（带模糊）
    count = np.zeros((height, width), dtype=np.float32)
    np.add.at(count, (y_all, x_all), 1)

    if use_gaussian and blur_ksize > 0:
        count = cv2.GaussianBlur(count, (blur_ksize, blur_ksize), 0)

    img[:, :, 2] = cv2.normalize(count, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return img


def generate_event_frames_from_npz(events_npz: str, output_dir: str,
                                   accumulation_time=0.025,  # 与etram接近
                                   height=720, width=1280):
    """统一生成函数（供训练后验证或GUI批量生成使用）"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(events_npz)
    events = data['events']
    print(f"加载事件: {len(events):,} 个 | 累积窗口: {accumulation_time*1000}ms")

    max_t = events[:, 0].max() if len(events) > 0 else 0
    frame_count = int(max_t / accumulation_time) + 2

    for frame_idx in tqdm(range(frame_count), desc="生成多通道帧"):
        t_start = frame_idx * accumulation_time
        t_end = t_start + accumulation_time

        start_idx = np.searchsorted(events[:, 0], t_start, side='left')
        end_idx = np.searchsorted(events[:, 0], t_end, side='right')
        window = events[start_idx:end_idx]

        if len(window) < 10:   # 过滤极稀疏帧
            continue

        frame = events_to_multi_channel_frame(window, height, width)

        save_path = output_dir / f"multi_{frame_idx:06d}.jpg"
        cv2.imwrite(str(save_path), frame)

    print(f"✅ 多通道帧生成完成 → {output_dir}")


def generate_yolo_frames_from_v2e_txt(events_txt: str, output_dir: str,
                                      accumulation_time=0.030,  # 30ms，暗光下需要更长窗口
                                      height=720, width=1280,
                                      min_events_per_frame: int = 50):  # 过滤噪声帧
    """
    加强版：生成与训练格式一致的 3 通道 YOLO 帧
    """
    events_txt = Path(events_txt)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not events_txt.exists():
        print(f"❌ events.txt 不存在: {events_txt}")
        return

    # 获取时间范围
    min_t, max_t = None, None
    with open(events_txt, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'): continue
            try:
                min_t = float(line.split()[0])
                break
            except:
                pass

    with open(events_txt, 'rb') as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 1024 * 1024))
        data = f.read().decode('utf-8', errors='ignore')
        for line in reversed(data.splitlines()):
            line = line.strip()
            if line and not line.startswith('#'):
                try:
                    max_t = float(line.split()[0])
                    break
                except:
                    pass

    if min_t is None or max_t is None:
        print("❌ 无法获取时间范围")
        return

    num_frames = int((max_t - min_t) / accumulation_time) + 1
    print(
        f"🎬 生成 YOLO 3通道帧: {num_frames} 帧 | 窗口 {accumulation_time * 1000:.1f}ms | 最低事件数 {min_events_per_frame}")

    current_frame_idx = -1
    current_events = []
    saved = 0

    with open(events_txt, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="生成事件帧", unit="行"):
            line = line.strip()
            if not line or line.startswith('#'): continue
            parts = line.split()
            if len(parts) != 4: continue

            try:
                t = float(parts[0])
                x = int(parts[1])
                y = int(parts[2])
                p = int(parts[3])
            except:
                continue

            if not (0 <= x < width and 0 <= y < height):
                continue

            frame_idx = int((t - min_t) / accumulation_time)

            if frame_idx != current_frame_idx:
                # 保存上一帧
                if current_frame_idx >= 0 and len(current_events) >= min_events_per_frame:
                    events_arr = np.array(current_events, dtype=np.float32)
                    frame = events_to_multi_channel_frame(events_arr, height, width,
                                                          use_gaussian=True, blur_ksize=7,
                                                          min_events_per_pixel=2)  # v2e噪声多，阈值=2
                    frame = enhance_event_frame(frame)
                    cv2.imwrite(str(output_dir / f"yolo_{current_frame_idx:06d}.jpg"), frame)
                    saved += 1

                current_events = []
                current_frame_idx = frame_idx

            polarity = 1 if p > 0 else -1
            current_events.append([t, x, y, polarity])

    # 保存最后一帧
    if current_frame_idx >= 0 and len(current_events) >= min_events_per_frame:
        events_arr = np.array(current_events, dtype=np.float32)
        frame = events_to_multi_channel_frame(events_arr, height, width, use_gaussian=True, blur_ksize=7,
                                              min_events_per_pixel=2)
        frame = enhance_event_frame(frame)
        cv2.imwrite(str(output_dir / f"yolo_{current_frame_idx:06d}.jpg"), frame)
        saved += 1

    print(f"✅ 生成完成: {saved} 帧 → {output_dir}")


def enhance_event_frame(img):
    """后处理增强：平滑噪声，保留结构"""
    if img is None or img.size == 0:
        return img

    # 对 R 通道（密度）做中值滤波去噪，比 CLAHE 不容易放大噪声
    img[:, :, 2] = cv2.medianBlur(img[:, :, 2], 5)

    # 对 B/G 通道（正负事件）做轻微膨胀让点变粗
    kernel = np.ones((3, 3), np.uint8)
    img[:, :, 0] = cv2.dilate(img[:, :, 0], kernel, iterations=1)
    img[:, :, 1] = cv2.dilate(img[:, :, 1], kernel, iterations=1)

    return img