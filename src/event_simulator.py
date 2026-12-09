# src/event_simulator.py
from pathlib import Path
import cv2
import numpy as np
import torch
from tqdm import tqdm


class EventSimulator:
    def __init__(self, threshold=0.035, noise_threshold=0.008, device=None, downscale=True, denoise=False):
        self.threshold = float(threshold)
        self.noise_threshold = float(noise_threshold)
        # 有效对比度触发阈值（取 threshold 与 noise_threshold 的较大值，避免冗余判断）
        self.effective_threshold = max(self.threshold, self.noise_threshold)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.downscale = downscale
        self.denoise = denoise
        print(
            f"🚀 EventSimulator | threshold={self.threshold}, "
            f"effective_threshold={self.effective_threshold} | downscale={downscale}"
        )

    @staticmethod
    def _filter_isolated_pixels(mask: np.ndarray) -> np.ndarray:
        """过滤没有任何 8-邻域支撑的孤立单像素脉冲噪声"""
        if not mask.any():
            return mask
        neighbor_sum = cv2.boxFilter(mask.astype(np.uint8), ddepth=-1, ksize=(3, 3), normalize=False)
        # 自身为 1，若 3x3 内总数 >= 2 说明至少有一个相邻事件像素支撑
        return mask & (neighbor_sum >= 2)

    def simulate(self, video_path: str, output_npz: str = None, fps_boost: int = 1):
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"🎥 视频: {orig_w}x{orig_h} @ {fps:.1f}fps, 共 {total_frames} 帧")

        if self.downscale:
            target_w, target_h = 1280, 720
            print(f"   → 实时降采样到 {target_w}x{target_h}")
        else:
            target_w, target_h = orig_w, orig_h

        events = []
        prev_gray = None
        frame_idx = 0
        thr = self.effective_threshold

        pbar = tqdm(total=total_frames, desc="生成事件")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if self.downscale:
                frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            curr = torch.from_numpy(gray).to(self.device)

            if prev_gray is not None:
                for step in range(1, fps_boost + 1):
                    alpha = step / fps_boost
                    interp = prev_gray * (1 - alpha) + curr * alpha
                    prev_interp = (
                        prev_gray
                        if step == 1
                        else prev_gray * (1 - (step - 1) / fps_boost) + curr * ((step - 1) / fps_boost)
                    )
                    diff = interp - prev_interp
                    t = (frame_idx + (step - 1) / fps_boost) / fps

                    pos = diff > thr
                    neg = diff < -thr

                    if pos.any():
                        y, x = torch.where(pos)
                        events.append(
                            torch.stack(
                                [
                                    torch.full_like(y, t, dtype=torch.float32),
                                    x.float(),
                                    y.float(),
                                    torch.ones_like(y, dtype=torch.float32),
                                ],
                                dim=1,
                            )
                            .cpu()
                            .numpy()
                        )
                    if neg.any():
                        y, x = torch.where(neg)
                        events.append(
                            torch.stack(
                                [
                                    torch.full_like(y, t, dtype=torch.float32),
                                    x.float(),
                                    y.float(),
                                    torch.full_like(y, -1.0, dtype=torch.float32),
                                ],
                                dim=1,
                            )
                            .cpu()
                            .numpy()
                        )

            prev_gray = curr.clone()
            frame_idx += 1
            pbar.update(1)

            if frame_idx % 400 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        cap.release()
        pbar.close()

        all_events = np.vstack(events) if events else np.empty((0, 4), dtype=np.float32)
        print(f"✅ 总共生成 {len(all_events):,} 个事件")

        if output_npz:
            if len(all_events) > 50_000:
                Path(output_npz).parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(output_npz, events=all_events)
                print(f"💾 保存: {output_npz}")
            else:
                print("⚠️ 事件过少（<= 50,000），未保存；建议调低 threshold")

        return all_events

    def generate_3channel(self, prev_gray, curr_frame, height=720, width=1280):
        """
        从前一帧灰度 + 当前帧生成 3 通道事件图像（与 eTraM 训练时 BGR 布局一致）：
          prev_gray: float32 [0,1] 灰度图 (H,W)
          curr_frame: BGR 原始帧
          返回: (img, curr_gray), img 为 (H,W,3) uint8: ch0(B)=正事件, ch1(G)=负事件, ch2(R)=高斯密度
        """
        gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        diff = gray - prev_gray

        img = np.zeros((height, width, 3), dtype=np.uint8)
        thr = self.effective_threshold

        pos = diff > thr
        neg = diff < -thr

        if self.denoise:
            pos = self._filter_isolated_pixels(pos)
            neg = self._filter_isolated_pixels(neg)

        if pos.any():
            img[pos, 0] = 255
        if neg.any():
            img[neg, 1] = 255

        abs_diff = np.abs(diff).astype(np.float32)
        if abs_diff.max() > 0:
            abs_diff = cv2.GaussianBlur(abs_diff, (5, 5), 0)
            img[:, :, 2] = cv2.normalize(abs_diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        return img, gray
