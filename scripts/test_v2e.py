#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v2e 事件模拟器包装脚本 - 流式处理版（不爆内存）
在 histogram 模式下同步生成：
  - vis_XXXXXX.jpg : 高对比可视化展示帧（供界面显示）
  - yolo_XXXXXX.jpg: 与 eTraM 训练一致的黑底 3 通道推理帧（供 YOLO 推理）
"""
import argparse
import gc
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# 项目路径
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.event_frame_generator import counts_to_yolo_3channel_frame

V2E_DIR = ROOT / "v2e"
V2E_SCRIPT = V2E_DIR / "v2e.py"


def check_v2e_installed():
    if not V2E_SCRIPT.exists():
        print(f"❌ v2e.py 不存在: {V2E_SCRIPT}")
        return False
    return True


def run_v2e(video_path: Path, output_dir: Path, disable_slomo=False, **kwargs):
    """运行v2e生成事件"""
    default_args = {
        "--input": str(video_path),
        "--output_folder": str(output_dir),
        "--dvs_text": str(output_dir / "events.txt"),
        "--output_height": "720",
        "--output_width": "1280",
        "--pos_thres": "0.18",
        "--neg_thres": "0.18",
        "--sigma_thres": "0.02",
        "--cutoff_hz": "200",
        "--refractory_period": "0.0005",
        "--leak_rate_hz": "0.1",
        "--shot_noise_rate_hz": "0.0001",
        "--dvs_exposure": ["duration", "0.016"],
        "--auto_timestamp_resolution": "True",
    }

    bool_flags = ["--overwrite", "--skip_video_output", "--no_preview"]
    if disable_slomo:
        bool_flags.append("--disable_slomo")

    default_args.update(kwargs)

    cmd = [sys.executable, str(V2E_SCRIPT)]

    for flag in bool_flags:
        if flag not in cmd:
            cmd.append(flag)

    for key, value in default_args.items():
        if isinstance(value, list):
            cmd.append(key)
            cmd.extend([str(v) for v in value])
        else:
            cmd.extend([key, str(value)])

    print("🚀 运行v2e...")
    print(f"   视频: {video_path.name}")
    print(f"   命令: {' '.join(cmd[:6])} ...")
    print("   (v2e 输出直接显示在下方，如长时间无输出说明 v2e 卡住了)\n")

    try:
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print(f"\n❌ v2e运行失败 (返回码 {result.returncode})")
            return False
        print("\n✅ v2e运行完成")
        return True
    except FileNotFoundError:
        print(f"❌ Python 或 v2e.py 路径错误: {cmd[0]}, {V2E_SCRIPT}")
        return False
    except Exception as e:
        print(f"❌ v2e运行异常: {e}")
        return False


def get_events_time_range(events_txt: Path):
    """快速获取事件时间范围（不加载全部）"""
    print("📊 分析事件时间范围...")

    min_t = None
    max_t = None

    with open(events_txt, "r", encoding="utf-8") as f:
        for line in f:
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 1:
                    try:
                        min_t = float(parts[0])
                        break
                    except Exception:
                        pass

    with open(events_txt, "rb") as f:
        f.seek(0, 2)
        file_size = f.tell()
        f.seek(max(0, file_size - 1024 * 1024))
        data = f.read().decode("utf-8", errors="ignore")
        for line in reversed(data.splitlines()):
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 1:
                    try:
                        max_t = float(parts[0])
                        break
                    except Exception:
                        pass

    if min_t is not None and max_t is not None:
        duration = max_t - min_t
        print(f"   时间范围: {min_t:.2f}s - {max_t:.2f}s (时长: {duration:.2f}s)")
        return min_t, max_t
    print("   ❌ 无法获取时间范围")
    return None, None


def _write_empty_frame(output_dir: Path, frame_idx: int, mode: str, h: int, w: int, save_yolo_frames: bool):
    """为缺失事件或全空窗口写出占位帧，保证 vis 与 yolo 帧号严格逐帧对齐"""
    if mode == "histogram":
        vis_img = np.full((h, w, 3), 35, dtype=np.uint8)
        cv2.imwrite(str(output_dir / f"vis_{frame_idx:06d}.jpg"), vis_img)
        if save_yolo_frames:
            yolo_img = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.imwrite(str(output_dir / f"yolo_{frame_idx:06d}.jpg"), yolo_img)
    else:
        vis_img = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.imwrite(str(output_dir / f"vis_{frame_idx:06d}.jpg"), vis_img)


def events_to_frames_streaming(
    events_txt: Path,
    output_dir: Path,
    fps: int = 30,
    mode: str = "histogram",
    h: int = 720,
    w: int = 1280,
    save_yolo_frames: bool = True,
    min_events_per_pixel: int = 1,
):
    """流式处理事件到帧 - 不加载全部事件到内存"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    min_t, max_t = get_events_time_range(events_txt)
    if min_t is None or max_t is None:
        print("❌ 无法获取时间范围")
        return

    dt = 1.0 / fps
    duration = max_t - min_t
    num_frames = int(duration / dt) + 1

    print(f"\n🎬 生成 {num_frames} 帧 (模式: {mode}, save_yolo_frames={save_yolo_frames})...")
    print(f"   时间范围: [{min_t:.2f}, {max_t:.2f}]")

    frame_buf_size = 10
    frame_buffers = {}
    total_events = 0
    frame_event_counts = [0] * num_frames
    saved_indices = set()

    print("📖 流式读取事件...")

    with open(events_txt, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="处理事件", unit="行"):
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

                if not (0 <= x < w and 0 <= y < h):
                    continue

                frame_idx = int((t - min_t) / dt)
                if frame_idx < 0 or frame_idx >= num_frames:
                    continue

                total_events += 1
                frame_event_counts[frame_idx] += 1

                if frame_idx not in frame_buffers:
                    if len(frame_buffers) > frame_buf_size:
                        oldest = min(frame_buffers.keys())
                        save_frame(
                            frame_buffers[oldest],
                            output_dir,
                            oldest,
                            mode,
                            h,
                            w,
                            save_yolo_frames=save_yolo_frames,
                            min_events_per_pixel=min_events_per_pixel,
                        )
                        saved_indices.add(oldest)
                        del frame_buffers[oldest]
                        gc.collect()

                    if mode == "histogram":
                        frame_buffers[frame_idx] = {
                            "pos": np.zeros((h, w), dtype=np.uint32),
                            "neg": np.zeros((h, w), dtype=np.uint32),
                            "count": 0,
                        }
                    else:
                        frame_buffers[frame_idx] = {
                            "data": np.zeros((h, w), dtype=np.float32),
                            "count": 0,
                        }

                if mode == "histogram":
                    if p > 0:
                        frame_buffers[frame_idx]["pos"][y, x] += 1
                    else:
                        frame_buffers[frame_idx]["neg"][y, x] += 1
                elif mode == "time_surface":
                    frame_buffers[frame_idx]["data"][y, x] = max(
                        frame_buffers[frame_idx]["data"][y, x],
                        1.0 if p > 0 else 0.5,
                    )
                else:  # sbt
                    frame_buffers[frame_idx]["data"][y, x] = 1.0

                frame_buffers[frame_idx]["count"] += 1

            except (ValueError, IndexError):
                continue

    print("\n💾 保存剩余帧...")
    for frame_idx in sorted(frame_buffers.keys()):
        save_frame(
            frame_buffers[frame_idx],
            output_dir,
            frame_idx,
            mode,
            h,
            w,
            save_yolo_frames=save_yolo_frames,
            min_events_per_pixel=min_events_per_pixel,
        )
        saved_indices.add(frame_idx)

    # 补齐任何无事件的空帧，防止 vis_*.jpg 与 yolo_*.jpg / 原视频帧号错位
    for idx in range(num_frames):
        if idx not in saved_indices:
            _write_empty_frame(output_dir, idx, mode, h, w, save_yolo_frames)

    non_empty_frames = sum(1 for c in frame_event_counts if c > 0)
    print("\n✅ 可视化完成!")
    print(f"   总事件数: {total_events:,}")
    print(f"   有效帧数: {non_empty_frames}/{num_frames}")
    print(f"   输出目录: {output_dir}")
    if non_empty_frames > 0:
        print(f"   平均每帧事件数: {total_events / non_empty_frames:.0f}")


def save_frame(
    frame_data,
    output_dir,
    frame_idx,
    mode,
    h,
    w,
    save_yolo_frames=True,
    min_events_per_pixel=1,
):
    """保存单帧（histogram 模式下同时保存 vis_*.jpg 与对齐训练格式的 yolo_*.jpg）"""
    if mode == "histogram":
        if frame_data["count"] == 0:
            _write_empty_frame(output_dir, frame_idx, mode, h, w, save_yolo_frames)
            return

        pos_raw = frame_data["pos"].astype(np.float32)
        neg_raw = frame_data["neg"].astype(np.float32)

        # 1. 保存训练格式一致的黑底 3 通道 YOLO 推理帧 (ch0=Pos, ch1=Neg, ch2=Density)
        if save_yolo_frames:
            yolo_img = counts_to_yolo_3channel_frame(
                pos_count=pos_raw,
                neg_count=neg_raw,
                min_events_per_pixel=min_events_per_pixel,
                blur_ksize=5,
            )
            cv2.imwrite(str(output_dir / f"yolo_{frame_idx:06d}.jpg"), yolo_img)

        # 2. 保存高对比深灰背景可视化帧 vis_*.jpg
        pos = pos_raw.copy()
        neg = neg_raw.copy()

        pos_nz = pos[pos > 0]
        neg_nz = neg[neg > 0]

        if len(pos_nz) > 0:
            p_hi = np.percentile(pos_nz, 99)
            p_lo = np.percentile(pos_nz, 20)
            pos = np.clip((pos - p_lo) / max(p_hi - p_lo, 1), 0, 1)
            pos = np.power(pos, 0.5)

        if len(neg_nz) > 0:
            p_hi = np.percentile(neg_nz, 99)
            p_lo = np.percentile(neg_nz, 20)
            neg = np.clip((neg - p_lo) / max(p_hi - p_lo, 1), 0, 1)
            neg = np.power(neg, 0.5)

        if frame_data["count"] > 100:
            if pos.max() > 0:
                pos = cv2.medianBlur((pos * 255).astype(np.uint8), 3).astype(np.float32) / 255.0
            if neg.max() > 0:
                neg = cv2.medianBlur((neg * 255).astype(np.uint8), 3).astype(np.float32) / 255.0

        bg = 35
        event_mask = (pos > 0.01) | (neg > 0.01)

        vis_img = np.full((h, w, 3), bg, dtype=np.uint8)
        vis_img[:, :, 2] = np.where(
            event_mask, np.clip(pos * 255 + bg, 0, 255).astype(np.uint8), bg
        )
        vis_img[:, :, 1] = np.where(
            event_mask, np.clip(pos * 60 + bg, 0, 255).astype(np.uint8), bg
        )
        vis_img[:, :, 0] = np.where(
            event_mask, np.clip(neg * 255 + bg, 0, 255).astype(np.uint8), bg
        )
        vis_img[:, :, 1] = np.clip(
            vis_img[:, :, 1].astype(np.float32) + neg * 60, 0, 255
        ).astype(np.uint8)

    elif mode == "time_surface":
        data = frame_data["data"]
        if data.max() > 0:
            data = data / data.max()
        vis_img = (data * 255).astype(np.uint8)
        vis_img = cv2.applyColorMap(vis_img, cv2.COLORMAP_VIRIDIS)

    else:  # sbt
        data = frame_data["data"]
        kernel = np.ones((2, 2), np.uint8)
        data = cv2.dilate(data, kernel, iterations=1)
        vis_img = (data * 255).astype(np.uint8)
        vis_img = cv2.cvtColor(vis_img, cv2.COLOR_GRAY2BGR)

    cv2.imwrite(str(output_dir / f"vis_{frame_idx:06d}.jpg"), vis_img)


def main():
    parser = argparse.ArgumentParser(description="v2e事件模拟测试脚本 - 流式处理版")
    parser.add_argument("--video", type=str, required=True, help="输入视频路径")
    parser.add_argument("--output_name", type=str, default=None)
    parser.add_argument("--pos_thres", type=float, default=0.25)
    parser.add_argument("--neg_thres", type=float, default=0.25)
    parser.add_argument("--refractory", type=float, default=0.002)
    parser.add_argument("--disable_slomo", action="store_true", help="禁用 SuperSloMo 插帧")
    parser.add_argument(
        "--vis",
        type=str,
        default="histogram",
        choices=["histogram", "time_surface", "sbt", "none"],
    )
    parser.add_argument("--fps", type=int, default=0, help="直方图帧率，0=自动检测原视频帧率")
    parser.add_argument("--skip_v2e", action="store_true", help="强制跳过v2e")
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument(
        "--min_events_per_pixel",
        type=int,
        default=1,
        help="生成 yolo_*.jpg 时每个像素至少需要的事件数",
    )
    parser.add_argument(
        "--no_yolo_frames",
        action="store_true",
        help="仅输出 vis_*.jpg，不额外输出对齐训练格式的 yolo_*.jpg",
    )

    args = parser.parse_args()

    if not check_v2e_installed():
        return 1

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"❌ 视频不存在: {video_path}")
        return 1

    output_name = args.output_name or video_path.stem
    v2e_output_dir = ROOT / "data/processed/v2e_events" / output_name
    v2e_output_dir.mkdir(parents=True, exist_ok=True)

    events_txt = v2e_output_dir / "events.txt"

    fps = args.fps
    if fps <= 0:
        cap = cv2.VideoCapture(str(video_path))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        cap.release()
        print(f"🎬 自动检测视频帧率: {fps}fps")
    else:
        print(f"🎬 使用指定帧率: {fps}fps")

    if not args.skip_v2e and not events_txt.exists():
        print("🔄 events.txt 不存在，开始生成事件...")
        v2e_kwargs = {
            "--pos_thres": str(args.pos_thres),
            "--neg_thres": str(args.neg_thres),
            "--refractory_period": str(args.refractory),
            "--sigma_thres": "0.05",
            "--cutoff_hz": "100",
        }
        if not run_v2e(video_path, v2e_output_dir, disable_slomo=args.disable_slomo, **v2e_kwargs):
            return 1
    else:
        print("♻️  使用已存在的 events.txt，跳过v2e生成")

    if events_txt.exists():
        file_size_gb = events_txt.stat().st_size / (1024 ** 3)
        print(f"\n📄 事件文件大小: {file_size_gb:.2f} GB")
        if file_size_gb > 10:
            print(f"⚠️  文件过大 ({file_size_gb:.2f}GB)，将使用流式处理（内存安全）")

    if args.vis != "none":
        print(f"\n🎨 开始流式生成可视化帧 (模式: {args.vis}, 帧率: {fps}fps)...")
        vis_output_dir = ROOT / "data/processed/v2e_frames" / output_name
        events_to_frames_streaming(
            events_txt,
            vis_output_dir,
            fps=fps,
            mode=args.vis,
            h=args.height,
            w=args.width,
            save_yolo_frames=not args.no_yolo_frames,
            min_events_per_pixel=args.min_events_per_pixel,
        )

    print("\n" + "=" * 70)
    print("🎉 全部处理完成！")
    if events_txt.exists():
        print(f"   事件文件: {events_txt} ({events_txt.stat().st_size / (1024 ** 3):.2f} GB)")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
