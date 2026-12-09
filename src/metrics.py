# src/metrics.py
from datetime import datetime
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 设置中文字体
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False


class ComparisonMetrics:
    """事件相机 vs 传统相机 对比指标收集与分析类"""

    def __init__(self):
        self.frames = []
        self._recording = False

    def reset(self):
        """清空已记录的帧数据并停止记录"""
        self._recording = False
        self.frames = []

    def start_recording(self):
        """开始记录"""
        self._recording = True
        self.frames = []

    def stop_recording(self):
        """停止记录"""
        self._recording = False

    @property
    def is_recording(self):
        return self._recording

    @property
    def frame_count(self):
        return len(self.frames)

    def add_frame(self, rgb_result, event_result, frame_idx=0):
        """添加一帧的检测结果"""
        if not self._recording:
            return

        rgb_data = self._extract_detection_data(rgb_result)
        event_data = self._extract_detection_data(event_result)

        self.frames.append({
            "frame_idx": frame_idx,
            "rgb_count": rgb_data["count"],
            "rgb_avg_conf": rgb_data["avg_conf"],
            "event_count": event_data["count"],
            "event_avg_conf": event_data["avg_conf"],
        })

    def _extract_detection_data(self, result):
        """从YOLO结果中提取检测数量与平均置信度"""
        if result is None:
            return {"count": 0, "avg_conf": 0.0}

        try:
            boxes = result[0].boxes
            count = len(boxes)
            avg_conf = float(boxes.conf.mean()) if count > 0 else 0.0
            return {"count": count, "avg_conf": avg_conf}
        except Exception:
            return {"count": 0, "avg_conf": 0.0}

    def calculate_metrics(self, mode="video"):
        """计算对比或单模态检测指标"""
        if not self.frames:
            return None

        df = pd.DataFrame(self.frames)
        single_modal = mode == "etram"

        rgb_counts = df["rgb_count"]
        event_counts = df["event_count"]

        rgb_confs = df[df["rgb_count"] > 0]["rgb_avg_conf"]
        event_confs = df[df["event_count"] > 0]["event_avg_conf"]

        event_total = int(event_counts.sum())
        event_max = int(event_counts.max())
        event_min = int(event_counts.min())
        event_nonzero_ratio = float((event_counts > 0).mean())

        rgb_avg_count = float(rgb_counts.mean())
        event_avg_count = float(event_counts.mean())
        rgb_avg_conf = float(rgb_confs.mean()) if len(rgb_confs) > 0 else 0.0
        event_avg_conf = float(event_confs.mean()) if len(event_confs) > 0 else 0.0
        rgb_stability = self._calculate_stability(rgb_counts)
        event_stability = self._calculate_stability(event_counts)

        metrics = {
            "mode": mode,
            "single_modal": single_modal,
            "frame_count": len(self.frames),
            "rgb_avg_count": rgb_avg_count,
            "event_avg_count": event_avg_count,
            "event_total_count": event_total,
            "event_max_count": event_max,
            "event_min_count": event_min,
            "event_nonzero_ratio": event_nonzero_ratio,
            "rgb_avg_conf": rgb_avg_conf,
            "event_avg_conf": event_avg_conf,
            "rgb_stability": rgb_stability,
            "event_stability": event_stability,
            "rgb_counts": rgb_counts.tolist(),
            "event_counts": event_counts.tolist(),
            "rgb_confs": rgb_confs.tolist(),
            "event_confs": event_confs.tolist(),
            "frame_indices": df["frame_idx"].tolist(),
        }

        if single_modal:
            metrics["count_ratio"] = None
            metrics["conf_improvement"] = None
            metrics["advantage_score"] = None
            return metrics

        # 双模态对比指标：避免左侧全零时出现除零荒谬值
        if rgb_avg_count > 0:
            count_ratio = float(event_avg_count / rgb_avg_count)
        else:
            count_ratio = None
        metrics["count_ratio"] = count_ratio

        if rgb_avg_conf > 0:
            conf_improvement = (event_avg_conf - rgb_avg_conf) / rgb_avg_conf * 100.0
        else:
            conf_improvement = None
        metrics["conf_improvement"] = conf_improvement

        if count_ratio is not None:
            conf_term = 1.0 + (conf_improvement / 100.0 if conf_improvement is not None else 0.0)
            stab_term = event_stability / max(rgb_stability, 0.001)
            metrics["advantage_score"] = (
                0.4 * min(count_ratio, 2.0)
                + 0.3 * conf_term
                + 0.3 * min(stab_term, 2.0)
            )
        else:
            metrics["advantage_score"] = None

        return metrics

    def _calculate_stability(self, counts):
        """稳定性 = 1 / (1 + 变异系数)，越接近 1 越稳定"""
        if len(counts) == 0:
            return 0.0
        mean = counts.mean()
        if mean == 0:
            return 0.0
        cv = counts.std() / mean
        return float(1.0 / (1.0 + cv))

    def _mode_labels(self, mode, english=False):
        if english:
            if mode == "compare":
                return "Self-dev Algorithm", "v2e Algorithm", "Self-dev vs v2e Algorithm Comparison"
            if mode == "v2e":
                return "Traditional Camera", "v2e Event Camera", "Traditional Camera vs v2e Event Camera"
            if mode == "etram":
                return "Event Stream", "eTraM Real Event", "eTraM Real Event Data Detection"
            return "Traditional Camera", "Event Camera", "Event Camera vs Traditional Camera Comparison"

        if mode == "compare":
            return "自研算法", "v2e算法", "自研算法 vs v2e算法 对比报告"
        if mode == "v2e":
            return "传统相机", "v2e事件相机", "传统相机 vs v2e事件相机 对比报告"
        if mode == "etram":
            return "eTraM输入", "eTraM真实事件", "eTraM真实事件数据 检测报告"
        return "传统相机", "事件相机", "事件相机 vs 传统相机 对比报告"

    def generate_report_text(self, metrics=None, mode="video"):
        """生成文本报告（eTraM 单模态独立排版，避免无意义的除零对比）"""
        if metrics is None:
            metrics = self.calculate_metrics(mode=mode)
        if metrics is None:
            return "暂无数据，请先播放视频并记录检测结果"

        effective_mode = metrics.get("mode", mode)
        if metrics.get("single_modal") or effective_mode == "etram":
            return f"""
{'=' * 55}
        eTraM真实事件数据 检测报告 (单模态)
{'=' * 55}

 记录推理帧数: {metrics['frame_count']} 帧

┌───────────────────────────────────────────────────────┐
│  【检测统计】                                           │
│    总检测目标数: {metrics['event_total_count']} 个                          │
│    平均每帧检测: {metrics['event_avg_count']:.2f} 个/帧                        │
│    单帧最少 / 最多: {metrics['event_min_count']} / {metrics['event_max_count']} 个                      │
│    有效检出帧比例: {metrics['event_nonzero_ratio'] * 100:.1f}%                         │
└───────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────┐
│  【置信度与稳定性】                                     │
│    平均检测置信度: {metrics['event_avg_conf']:.3f}                           │
│    检测数量稳定性: {metrics['event_stability']:.3f}                           │
└───────────────────────────────────────────────────────┘

{'=' * 55}
 说明: eTraM 数据集无同步 RGB 视频流，仅统计事件模态检测表现；
       如需真值 mAP / Precision / Recall，请运行 scripts/test_etram_fixed.py。
{'=' * 55}
"""

        label_left, label_right, title = self._mode_labels(effective_mode, english=False)
        count_ratio = metrics.get("count_ratio")
        conf_imp = metrics.get("conf_improvement")
        adv_score = metrics.get("advantage_score")

        if count_ratio is not None:
            count_pct = abs(count_ratio - 1.0) * 100.0
            count_arrow = "↑" if count_ratio >= 1.0 else "↓"
            count_line = f"{label_right}平均检测: {metrics['event_avg_count']:.1f} 个/帧 {count_arrow}{count_pct:.1f}%"
            ratio_line = f"检测数量比: {count_ratio:.2f}"
        else:
            count_line = f"{label_right}平均检测: {metrics['event_avg_count']:.1f} 个/帧 (左侧未检出目标)"
            ratio_line = "检测数量比: N/A (左侧平均为 0)"

        if conf_imp is not None:
            conf_pct = abs(conf_imp)
            conf_arrow = "↑" if conf_imp >= 0 else "↓"
            conf_line = f"{label_right}平均置信度: {metrics['event_avg_conf']:.3f} {conf_arrow}{conf_pct:.1f}%"
        else:
            conf_line = f"{label_right}平均置信度: {metrics['event_avg_conf']:.3f}"

        stability_advantage = (
            label_right if metrics["event_stability"] > metrics["rgb_stability"] else label_left
        )

        key_findings = []
        if count_ratio is not None:
            if count_ratio > 1.1:
                key_findings.append(f"✓ {label_right}检测数量多 {(count_ratio - 1.0) * 100:.1f}%")
            elif count_ratio < 0.9:
                key_findings.append(f"✗ {label_left}检测数量多 {(1.0 - count_ratio) * 100:.1f}%")
        elif metrics["event_avg_count"] > 0:
            key_findings.append(f"✓ {label_left}无有效检出时，{label_right}仍保持平均 {metrics['event_avg_count']:.1f} 个/帧检出")

        if conf_imp is not None:
            if conf_imp > 5:
                key_findings.append(f"✓ {label_right}置信度高 {conf_imp:.1f}%")
            elif conf_imp < -5:
                key_findings.append(f"✗ {label_left}置信度高 {abs(conf_imp):.1f}%")

        if metrics["event_stability"] > metrics["rgb_stability"] * 1.1:
            key_findings.append(f"✓ {label_right}检测更稳定")

        findings_text = "\n".join(key_findings) if key_findings else "• 两者性能相近"
        adv_str = f"{adv_score:.2f}" if adv_score is not None else "N/A"

        return f"""
{'=' * 55}
        {title}
{'=' * 55}

 记录帧数: {metrics['frame_count']}帧

───────────────────────────────────────────────────────
 【关键发现】
{findings_text}
───────────────────────────────────────────────────────

┌───────────────────────────────────────────────────────┐
│  【检测性能】                                           │
│    {label_left}平均检测: {metrics['rgb_avg_count']:.1f} 个/帧                    │
│    {count_line}                │
│    {ratio_line}                           │
└───────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────┐
│  【置信度】                                             │
│    {label_left}平均置信度: {metrics['rgb_avg_conf']:.3f}                       │
│    {conf_line}                  │
└───────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────┐
│  【检测稳定性】                                         │
│    {label_left}稳定性: {metrics['rgb_stability']:.3f}                          │
│    {label_right}稳定性: {metrics['event_stability']:.3f}                          │
│    结论: {stability_advantage}检测更稳定                           │
└───────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────┐
│  【综合优势评分】                                       │
│    {label_right}综合优势评分: {adv_str}                       │
│    评分 > 1 表示{label_right}有优势                          │
└───────────────────────────────────────────────────────┘

{'=' * 55}
 结论: {label_right}在{self._get_conclusion(metrics, label_left)}
{'=' * 55}
"""

    def _get_conclusion(self, metrics, label_left="传统相机"):
        advantages = []
        count_ratio = metrics.get("count_ratio")
        conf_imp = metrics.get("conf_improvement")

        if count_ratio is not None and count_ratio > 1.1:
            advantages.append("检测数量")
        if conf_imp is not None and conf_imp > 5:
            advantages.append("检测置信度")
        if metrics["event_stability"] > metrics["rgb_stability"] * 1.1:
            advantages.append("检测稳定性")

        if not advantages:
            return f"各项指标上与{label_left}表现相当"
        return "、".join(advantages) + "上表现更优"

    def generate_charts(self, output_dir, metrics=None, mode="video"):
        """生成 2x2 对比或单模态分析图表"""
        if metrics is None:
            metrics = self.calculate_metrics(mode=mode)
        if metrics is None:
            return None

        effective_mode = metrics.get("mode", mode)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        chart_path = output_dir / f"comparison_{timestamp}.png"

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        frames = metrics["frame_indices"]

        if metrics.get("single_modal") or effective_mode == "etram":
            fig.suptitle("eTraM Real Event Data Detection Summary", fontsize=16, fontweight="bold")

            # 1. 每帧检测数量曲线
            ax1 = axes[0, 0]
            ax1.plot(frames, metrics["event_counts"], label="eTraM Event", color="#4ECDC4", linewidth=1.8)
            ax1.fill_between(frames, metrics["event_counts"], alpha=0.25, color="#4ECDC4")
            ax1.set_xlabel("Frame Index")
            ax1.set_ylabel("Detection Count")
            ax1.set_title("Event Detection Count per Frame")
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # 2. 置信度分布箱线图
            ax2 = axes[0, 1]
            if metrics["event_confs"]:
                bp = ax2.boxplot([metrics["event_confs"]], labels=["eTraM Event"], patch_artist=True)
                bp["boxes"][0].set_facecolor("#4ECDC4")
                bp["boxes"][0].set_alpha(0.75)
            ax2.set_ylabel("Confidence Score")
            ax2.set_title("Confidence Distribution")
            ax2.grid(True, alpha=0.3, axis="y")

            # 3. 每帧目标数分布直方图
            ax3 = axes[1, 0]
            counts_arr = metrics["event_counts"]
            bins = max(1, min(15, int(max(counts_arr) - min(counts_arr) + 1))) if counts_arr else 5
            ax3.hist(counts_arr, bins=bins, color="#4ECDC4", edgecolor="white", alpha=0.85)
            ax3.set_xlabel("Detections per Frame")
            ax3.set_ylabel("Frame Frequency")
            ax3.set_title("Per-Frame Detection Count Distribution")
            ax3.grid(True, alpha=0.3, axis="y")

            # 4. 关键归一化指标柱状图
            ax4 = axes[1, 1]
            metric_names = ["Avg Confidence", "Stability", "Valid Frame Rate"]
            metric_vals = [
                metrics["event_avg_conf"],
                metrics["event_stability"],
                metrics["event_nonzero_ratio"],
            ]
            bars = ax4.bar(metric_names, metric_vals, color=["#4ECDC4", "#45B7D1", "#96CEB4"], alpha=0.85)
            ax4.set_ylim(0, 1.15)
            ax4.set_ylabel("Score (0~1)")
            ax4.set_title("Key Detection Metrics")
            ax4.grid(True, alpha=0.3, axis="y")
            for bar, val in zip(bars, metric_vals):
                ax4.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.02,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                )

            plt.tight_layout()
            fig.savefig(chart_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            return str(chart_path)

        # 双模态对比图
        label_left, label_right, chart_title = self._mode_labels(effective_mode, english=True)
        fig.suptitle(chart_title, fontsize=16, fontweight="bold")

        # 1. 检测数量对比（折线图）
        ax1 = axes[0, 0]
        ax1.plot(frames, metrics["rgb_counts"], label=label_left, color="#FF6B6B", linewidth=1.5, alpha=0.8)
        ax1.plot(frames, metrics["event_counts"], label=label_right, color="#4ECDC4", linewidth=1.5, alpha=0.8)
        ax1.fill_between(frames, metrics["rgb_counts"], alpha=0.2, color="#FF6B6B")
        ax1.fill_between(frames, metrics["event_counts"], alpha=0.2, color="#4ECDC4")
        ax1.set_xlabel("Frame Index")
        ax1.set_ylabel("Detection Count")
        ax1.set_title("Detection Count per Frame")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 置信度分布（箱线图）
        ax2 = axes[0, 1]
        conf_data = []
        conf_labels = []
        if metrics["rgb_confs"]:
            conf_data.append(metrics["rgb_confs"])
            conf_labels.append(label_left.replace(" ", "\n"))
        if metrics["event_confs"]:
            conf_data.append(metrics["event_confs"])
            conf_labels.append(label_right.replace(" ", "\n"))

        if conf_data:
            bp = ax2.boxplot(conf_data, labels=conf_labels, patch_artist=True)
            colors = ["#FF6B6B", "#4ECDC4"]
            for patch, color in zip(bp["boxes"], colors[: len(conf_data)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
        ax2.set_ylabel("Confidence Score")
        ax2.set_title("Confidence Distribution")
        ax2.grid(True, alpha=0.3, axis="y")

        # 3. 检测稳定性（柱状图）
        ax3 = axes[1, 0]
        x = np.arange(2)
        width = 0.35
        stability_values = [metrics["rgb_stability"], metrics["event_stability"]]
        bars = ax3.bar(x, stability_values, width, color=["#FF6B6B", "#4ECDC4"], alpha=0.8)
        ax3.set_ylabel("Stability Score")
        ax3.set_title("Detection Stability")
        ax3.set_xticks(x)
        ax3.set_xticklabels([label_left, label_right])
        ax3.set_ylim(0, 1.1)
        ax3.grid(True, alpha=0.3, axis="y")
        for bar, val in zip(bars, stability_values):
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.02,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        # 4. 综合优势雷达图：先移除占位的笛卡尔子图，防止背景方框叠层
        axes[1, 1].remove()
        ax4 = fig.add_subplot(2, 2, 4, polar=True)
        categories = ["Detection\nCount", "Confidence", "Stability"]

        max_cnt = max(metrics["rgb_avg_count"], metrics["event_avg_count"], 1e-6)
        max_conf = max(metrics["rgb_avg_conf"], metrics["event_avg_conf"], 1e-6)
        rgb_scores = [
            metrics["rgb_avg_count"] / max_cnt,
            metrics["rgb_avg_conf"] / max_conf,
            metrics["rgb_stability"],
        ]
        event_scores = [
            metrics["event_avg_count"] / max_cnt,
            metrics["event_avg_conf"] / max_conf,
            metrics["event_stability"],
        ]

        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        rgb_scores += rgb_scores[:1]
        event_scores += event_scores[:1]

        ax4.plot(angles, rgb_scores, "o-", color="#FF6B6B", linewidth=2, label=label_left)
        ax4.fill(angles, rgb_scores, alpha=0.15, color="#FF6B6B")
        ax4.plot(angles, event_scores, "o-", color="#4ECDC4", linewidth=2, label=label_right)
        ax4.fill(angles, event_scores, alpha=0.15, color="#4ECDC4")
        ax4.set_ylim(0, 1.1)
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(categories)
        ax4.set_title("Normalized Performance Radar", pad=16)
        ax4.legend(loc="upper right", bbox_to_anchor=(1.32, 1.08))

        plt.tight_layout()
        fig.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(chart_path)

    def export_to_csv(self, output_dir, metrics=None, mode="video"):
        """导出汇总与逐帧指标到 CSV"""
        if metrics is None:
            metrics = self.calculate_metrics(mode=mode)
        if metrics is None:
            return None

        effective_mode = metrics.get("mode", mode)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if metrics.get("single_modal") or effective_mode == "etram":
            summary_data = {
                "Metric": [
                    "Total Frames",
                    "Total Detections",
                    "Avg Detection per Frame",
                    "Min Detection per Frame",
                    "Max Detection per Frame",
                    "Valid Detection Frame Ratio",
                    "Avg Confidence",
                    "Stability",
                ],
                "Value": [
                    metrics["frame_count"],
                    metrics["event_total_count"],
                    metrics["event_avg_count"],
                    metrics["event_min_count"],
                    metrics["event_max_count"],
                    metrics["event_nonzero_ratio"],
                    metrics["event_avg_conf"],
                    metrics["event_stability"],
                ],
            }
            frame_data = pd.DataFrame(self.frames)[["frame_idx", "event_count", "event_avg_conf"]]
        else:
            left_name, right_name, _ = self._mode_labels(effective_mode, english=True)
            summary_data = {
                "Metric": [
                    "Total Frames",
                    f"{left_name} Avg Detection",
                    f"{right_name} Avg Detection",
                    "Detection Count Ratio",
                    f"{left_name} Avg Confidence",
                    f"{right_name} Avg Confidence",
                    "Confidence Improvement (%)",
                    f"{left_name} Stability",
                    f"{right_name} Stability",
                    "Advantage Score",
                ],
                "Value": [
                    metrics["frame_count"],
                    metrics["rgb_avg_count"],
                    metrics["event_avg_count"],
                    metrics["count_ratio"] if metrics["count_ratio"] is not None else "N/A",
                    metrics["rgb_avg_conf"],
                    metrics["event_avg_conf"],
                    metrics["conf_improvement"] if metrics["conf_improvement"] is not None else "N/A",
                    metrics["rgb_stability"],
                    metrics["event_stability"],
                    metrics["advantage_score"] if metrics["advantage_score"] is not None else "N/A",
                ],
            }
            frame_data = pd.DataFrame(self.frames)

        summary_path = output_dir / f"metrics_summary_{timestamp}.csv"
        pd.DataFrame(summary_data).to_csv(summary_path, index=False, encoding="utf-8-sig")

        frame_path = output_dir / f"metrics_frames_{timestamp}.csv"
        frame_data.to_csv(frame_path, index=False, encoding="utf-8-sig")

        return str(summary_path)

    def export_report_to_txt(self, output_dir, report_text=None):
        """导出文本报告到文件"""
        if report_text is None:
            report_text = self.generate_report_text()

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = output_dir / f"report_{timestamp}.txt"

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)

        return str(report_path)

    def generate_inline_chart(self, metrics=None, mode="video"):
        """生成可在文本框中显示的 ASCII 图表"""
        if metrics is None:
            metrics = self.calculate_metrics(mode=mode)
        if metrics is None:
            return ""

        effective_mode = metrics.get("mode", mode)
        max_width = 30

        if metrics.get("single_modal") or effective_mode == "etram":
            conf_len = int(min(1.0, metrics["event_avg_conf"]) * max_width)
            stab_len = int(min(1.0, metrics["event_stability"]) * max_width)
            ratio_len = int(min(1.0, metrics["event_nonzero_ratio"]) * max_width)
            return f"""
┌──────────────────────────────────────────────────────────────────┐
│                    【eTraM 事件检测概览】                         │
├──────────────────────────────────────────────────────────────────┤
│  平均检测: {metrics['event_avg_count']:.2f} 个/帧 (总计 {metrics['event_total_count']} 个)                     │
│  平均置信度: {'█' * conf_len}{'░' * (max_width - conf_len)} {metrics['event_avg_conf']:.3f}      │
│  检测稳定性: {'█' * stab_len}{'░' * (max_width - stab_len)} {metrics['event_stability']:.3f}      │
│  有效检出率: {'█' * ratio_len}{'░' * (max_width - ratio_len)} {metrics['event_nonzero_ratio'] * 100:.1f}%      │
└──────────────────────────────────────────────────────────────────┘
"""

        label_left, label_right, _ = self._mode_labels(effective_mode, english=False)

        rgb_count = metrics["rgb_avg_count"]
        event_count = metrics["event_avg_count"]
        max_count = max(rgb_count, event_count, 0.001)
        rgb_bar_len = int(rgb_count / max_count * max_width)
        event_bar_len = int(event_count / max_count * max_width)

        rgb_conf = metrics["rgb_avg_conf"]
        event_conf = metrics["event_avg_conf"]
        max_conf = max(rgb_conf, event_conf, 0.001)
        rgb_conf_bar_len = int(rgb_conf / max_conf * max_width)
        event_conf_bar_len = int(event_conf / max_conf * max_width)

        rgb_stab = metrics["rgb_stability"]
        event_stab = metrics["event_stability"]
        rgb_stab_bar_len = int(rgb_stab * max_width)
        event_stab_bar_len = int(event_stab * max_width)

        def pad_label(label, width=10):
            return label.ljust(width)

        return f"""
┌──────────────────────────────────────────────────────────────────┐
│                      【可视化对比】                               │
├──────────────────────────────────────────────────────────────────┤
│  检测数量:                                                        │
│    {pad_label(label_left)}: {'█' * rgb_bar_len}{'░' * (max_width - rgb_bar_len)} {rgb_count:.1f}个/帧  │
│    {pad_label(label_right)}: {'█' * event_bar_len}{'░' * (max_width - event_bar_len)} {event_count:.1f}个/帧  │
│                                                                  │
│  置信度:                                                          │
│    {pad_label(label_left)}: {'█' * rgb_conf_bar_len}{'░' * (max_width - rgb_conf_bar_len)} {rgb_conf:.3f}      │
│    {pad_label(label_right)}: {'█' * event_conf_bar_len}{'░' * (max_width - event_conf_bar_len)} {event_conf:.3f}      │
│                                                                  │
│  检测稳定性:                                                      │
│    {pad_label(label_left)}: {'█' * rgb_stab_bar_len}{'░' * (max_width - rgb_stab_bar_len)} {rgb_stab:.3f}      │
│    {pad_label(label_right)}: {'█' * event_stab_bar_len}{'░' * (max_width - event_stab_bar_len)} {event_stab:.3f}      │
└──────────────────────────────────────────────────────────────────┘
"""

    def generate_mini_chart_png(self, output_dir, metrics=None, mode="video"):
        """生成小型 1x3 对比或单模态图表"""
        if metrics is None:
            metrics = self.calculate_metrics(mode=mode)
        if metrics is None:
            return None

        effective_mode = metrics.get("mode", mode)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        chart_path = output_dir / f"mini_chart_{timestamp}.png"

        fig, axes = plt.subplots(1, 3, figsize=(12, 3))

        if metrics.get("single_modal") or effective_mode == "etram":
            titles = ["Avg Detection Count", "Avg Confidence", "Stability"]
            vals = [metrics["event_avg_count"], metrics["event_avg_conf"], metrics["event_stability"]]
            ylims = [None, (0, 1.1), (0, 1.1)]
            for ax, t, v, yl in zip(axes, titles, vals, ylims):
                bar = ax.bar([0], [v], width=0.45, color="#4ECDC4", alpha=0.85)
                ax.set_title(t)
                ax.set_xticks([0])
                ax.set_xticklabels(["eTraM Event"])
                if yl:
                    ax.set_ylim(*yl)
                ax.grid(True, alpha=0.3, axis="y")
                ax.text(
                    bar[0].get_x() + bar[0].get_width() / 2.0,
                    bar[0].get_height() + (0.02 if yl else max(v * 0.03, 0.05)),
                    f"{v:.2f}" if yl is None else f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                )
            plt.tight_layout()
            fig.savefig(chart_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            return str(chart_path)

        if effective_mode == "compare":
            label_left, label_right = "Self-dev", "v2e"
        elif effective_mode == "v2e":
            label_left, label_right = "RGB", "v2e Event"
        else:
            label_left, label_right = "RGB", "Event"

        x = np.arange(2)

        ax1 = axes[0]
        count_values = [metrics["rgb_avg_count"], metrics["event_avg_count"]]
        bars = ax1.bar(x, count_values, color=["#FF6B6B", "#4ECDC4"], alpha=0.8)
        ax1.set_ylabel("Avg Count")
        ax1.set_title("Detection Count")
        ax1.set_xticks(x)
        ax1.set_xticklabels([label_left, label_right])
        ax1.grid(True, alpha=0.3, axis="y")
        for bar, val in zip(bars, count_values):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.02,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        ax2 = axes[1]
        conf_values = [metrics["rgb_avg_conf"], metrics["event_avg_conf"]]
        bars = ax2.bar(x, conf_values, color=["#FF6B6B", "#4ECDC4"], alpha=0.8)
        ax2.set_ylabel("Avg Confidence")
        ax2.set_title("Confidence")
        ax2.set_xticks(x)
        ax2.set_xticklabels([label_left, label_right])
        ax2.set_ylim(0, 1.1)
        ax2.grid(True, alpha=0.3, axis="y")
        for bar, val in zip(bars, conf_values):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        ax3 = axes[2]
        stab_values = [metrics["rgb_stability"], metrics["event_stability"]]
        bars = ax3.bar(x, stab_values, color=["#FF6B6B", "#4ECDC4"], alpha=0.8)
        ax3.set_ylabel("Stability")
        ax3.set_title("Stability")
        ax3.set_xticks(x)
        ax3.set_xticklabels([label_left, label_right])
        ax3.set_ylim(0, 1.1)
        ax3.grid(True, alpha=0.3, axis="y")
        for bar, val in zip(bars, stab_values):
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.02,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        plt.tight_layout()
        fig.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(chart_path)
