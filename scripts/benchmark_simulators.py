#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
端到端事件模拟器性能基准脚本：
实测同一段视频下「自研帧差模拟器 (EventSimulator)」与「开源物理模拟器 (v2e)」
生成原始事件流的真实耗时、单帧均摊耗时 (ms/帧)、吞吐帧率 (FPS) 与事件数量。
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.event_simulator import EventSimulator
from scripts.test_v2e import check_v2e_installed, run_v2e


def extract_video_clip(src_video: Path, dst_video: Path, max_frames: int):
    """截取前 max_frames 帧用于快速基准测试"""
    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {src_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst_video), fourcc, fps, (w, h))

    count = 0
    while count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        count += 1

    cap.release()
    writer.release()
    return count, fps, (w, h)


def count_v2e_events(events_txt: Path) -> int:
    if not events_txt.exists():
        return 0
    cnt = 0
    with open(events_txt, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                cnt += 1
    return cnt


def parse_args():
    parser = argparse.ArgumentParser(description="EventSimulator vs v2e 端到端生成速度基准测试")
    parser.add_argument("--video", type=Path, required=True, help="输入测试视频路径")
    parser.add_argument("--max-frames", type=int, default=0, help="仅截取前 N 帧测试 (0=使用完整视频)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "result/benchmark", help="报告输出目录")
    parser.add_argument("--disable-slomo", action="store_true", help="运行 v2e 时禁用 SuperSloMo")
    parser.add_argument("--downscale", action="store_true", help="自研模拟器启用 1280x720 降采样")
    parser.add_argument("--skip-v2e", action="store_true", help="仅测试自研模拟器，跳过 v2e")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.video.exists():
        print(f"❌ 视频不存在: {args.video}")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ev_bench_"))

    try:
        cap = cv2.VideoCapture(str(args.video))
        orig_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        if args.max_frames > 0 and args.max_frames < orig_frames:
            target_video = tmp_dir / f"clip_{args.max_frames}.mp4"
            num_frames, fps, (w, h) = extract_video_clip(args.video, target_video, args.max_frames)
            print(f"🎬 已截取前 {num_frames} 帧进行测试 ({w}x{h} @ {fps:.1f}fps)")
        else:
            target_video = args.video
            num_frames, fps, (w, h) = orig_frames, orig_fps, (orig_w, orig_h)
            print(f"🎬 使用完整视频测试: {args.video.name} ({num_frames}帧, {w}x{h} @ {fps:.1f}fps)")

        # 1. 测试自研帧差模拟器
        sim = EventSimulator(threshold=0.035, noise_threshold=0.008, downscale=args.downscale)
        t0 = time.perf_counter()
        ours_events = sim.simulate(str(target_video), output_npz=None, fps_boost=1)
        ours_total_s = time.perf_counter() - t0
        ours_ms = (ours_total_s / max(num_frames, 1)) * 1000.0
        ours_fps = num_frames / max(ours_total_s, 1e-6)

        result = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "video": str(args.video),
            "frames": num_frames,
            "resolution": f"{w}x{h}",
            "ours": {
                "total_seconds": ours_total_s,
                "ms_per_frame": ours_ms,
                "fps": ours_fps,
                "event_count": int(len(ours_events)),
            },
            "v2e": None,
            "speedup_vs_v2e": None,
        }

        # 2. 测试 v2e 模拟器
        if not args.skip_v2e:
            if not check_v2e_installed():
                print("⚠️ 未检测到 v2e/v2e.py，跳过 v2e 测试")
            else:
                v2e_out = tmp_dir / "v2e_out"
                v2e_out.mkdir(parents=True, exist_ok=True)
                t1 = time.perf_counter()
                ok = run_v2e(target_video, v2e_out, disable_slomo=args.disable_slomo)
                v2e_total_s = time.perf_counter() - t1
                if ok:
                    v2e_events_cnt = count_v2e_events(v2e_out / "events.txt")
                    v2e_ms = (v2e_total_s / max(num_frames, 1)) * 1000.0
                    v2e_fps = num_frames / max(v2e_total_s, 1e-6)
                    result["v2e"] = {
                        "total_seconds": v2e_total_s,
                        "ms_per_frame": v2e_ms,
                        "fps": v2e_fps,
                        "event_count": v2e_events_cnt,
                        "disable_slomo": args.disable_slomo,
                    }
                    result["speedup_vs_v2e"] = v2e_total_s / max(ours_total_s, 1e-6)

        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = args.output_dir / f"benchmark_summary_{ts_tag}.json"
        txt_path = args.output_dir / f"benchmark_report_{ts_tag}.txt"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        lines = [
            "=" * 60,
            "端到端事件生成效率基准报告 (EventSimulator vs v2e)",
            "=" * 60,
            f"测试视频: {args.video.name} | 帧数: {num_frames} | 分辨率: {w}x{h}",
            "",
            "【自研帧差模拟器 EventSimulator】",
            f"  总耗时   : {ours_total_s:.2f} s",
            f"  单帧耗时 : {ours_ms:.2f} ms/帧 ({ours_fps:.1f} FPS)",
            f"  生成事件 : {len(ours_events):,} 个",
        ]
        if result["v2e"] is not None:
            v = result["v2e"]
            lines.extend([
                "",
                f"【v2e 物理模拟器 (disable_slomo={args.disable_slomo})】",
                f"  总耗时   : {v['total_seconds']:.2f} s",
                f"  单帧耗时 : {v['ms_per_frame']:.2f} ms/帧 ({v['fps']:.1f} FPS)",
                f"  生成事件 : {v['event_count']:,} 个",
                "",
                f"【加速比】自研模拟器相对 v2e 速度提升: {result['speedup_vs_v2e']:.2f}x",
            ])
        lines.append("=" * 60)
        report_text = "\n".join(lines) + "\n"
        txt_path.write_text(report_text, encoding="utf-8")

        print("\n" + report_text)
        print(f"📄 基准结果已保存: {json_path}")
        print(f"📄 基准报告已保存: {txt_path}")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
