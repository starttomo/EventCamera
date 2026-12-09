# src/metrics.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib
from pathlib import Path
from datetime import datetime

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False


class ComparisonMetrics:
    """事件相机 vs 传统相机 对比指标收集与分析类"""

    def __init__(self):
        self.frames = []  # 存储每帧检测结果
        self._recording = False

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
        """添加一帧的检测结果

        Args:
            rgb_result: YOLO检测结果（传统相机）
            event_result: YOLO检测结果（事件相机）
            frame_idx: 帧索引
        """
        if not self._recording:
            return

        # 提取RGB检测信息
        rgb_data = self._extract_detection_data(rgb_result)

        # 提取Event检测信息
        event_data = self._extract_detection_data(event_result)

        self.frames.append({
            'frame_idx': frame_idx,
            'rgb_count': rgb_data['count'],
            'rgb_avg_conf': rgb_data['avg_conf'],
            'event_count': event_data['count'],
            'event_avg_conf': event_data['avg_conf'],
        })

    def _extract_detection_data(self, result):
        """从YOLO结果中提取检测数据

        Args:
            result: YOLO检测结果

        Returns:
            dict: 包含 count 和 avg_conf
        """
        if result is None:
            return {'count': 0, 'avg_conf': 0.0}

        try:
            boxes = result[0].boxes
            count = len(boxes)
            if count > 0:
                avg_conf = float(boxes.conf.mean())
            else:
                avg_conf = 0.0
            return {'count': count, 'avg_conf': avg_conf}
        except:
            return {'count': 0, 'avg_conf': 0.0}

    def calculate_metrics(self):
        """计算所有对比指标

        Returns:
            dict: 包含所有计算后的指标
        """
        if not self.frames:
            return None

        df = pd.DataFrame(self.frames)

        # 检测数量
        rgb_counts = df['rgb_count']
        event_counts = df['event_count']

        # 置信度（只统计有检测的帧）
        rgb_confs = df[df['rgb_count'] > 0]['rgb_avg_conf']
        event_confs = df[df['event_count'] > 0]['event_avg_conf']

        # 计算指标
        metrics = {
            'frame_count': len(self.frames),

            # 检测数量
            'rgb_avg_count': float(rgb_counts.mean()),
            'event_avg_count': float(event_counts.mean()),
            'count_ratio': float(event_counts.mean() / max(rgb_counts.mean(), 0.001)),

            # 置信度
            'rgb_avg_conf': float(rgb_confs.mean()) if len(rgb_confs) > 0 else 0.0,
            'event_avg_conf': float(event_confs.mean()) if len(event_confs) > 0 else 0.0,

            # 检测稳定性（使用变异系数的倒数，越接近1越稳定）
            'rgb_stability': self._calculate_stability(rgb_counts),
            'event_stability': self._calculate_stability(event_counts),

            # 原始数据（用于图表）
            'rgb_counts': rgb_counts.tolist(),
            'event_counts': event_counts.tolist(),
            'rgb_confs': rgb_confs.tolist(),
            'event_confs': event_confs.tolist(),
            'frame_indices': df['frame_idx'].tolist(),
        }

        # 置信度提升百分比
        if metrics['rgb_avg_conf'] > 0:
            metrics['conf_improvement'] = (
                (metrics['event_avg_conf'] - metrics['rgb_avg_conf'])
                / metrics['rgb_avg_conf'] * 100
            )
        else:
            metrics['conf_improvement'] = 0.0

        # 综合优势评分（加权平均）
        metrics['advantage_score'] = (
            0.4 * min(metrics['count_ratio'], 2.0) +
            0.3 * (1 + metrics['conf_improvement'] / 100) +
            0.3 * (metrics['event_stability'] / max(metrics['rgb_stability'], 0.001))
        )

        return metrics

    def _calculate_stability(self, counts):
        """计算检测稳定性

        稳定性 = 1 / (1 + 变异系数)
        变异系数 = 标准差 / 均值
        """
        if len(counts) == 0:
            return 0.0

        mean = counts.mean()
        if mean == 0:
            return 0.0

        cv = counts.std() / mean  # 变异系数
        stability = 1 / (1 + cv)
        return float(stability)

    def generate_report_text(self, metrics=None, mode='video'):
        """生成文本报告

        Args:
            metrics: 预计算的指标，如果为None则自动计算
            mode: 当前模式 'video'=普通视频, 'compare'=算法对比, 'v2e'=v2e对比, 'etram'=eTraM

        Returns:
            str: 格式化的文本报告
        """
        if metrics is None:
            metrics = self.calculate_metrics()

        if metrics is None:
            return "暂无数据，请先播放视频并记录检测结果"

        # 根据模式确定标签名称
        if mode == 'compare':
            label_left = "自研算法"
            label_right = "v2e算法"
            title = "自研算法 vs v2e算法 对比报告"
        elif mode == 'v2e':
            label_left = "传统相机"
            label_right = "v2e事件相机"
            title = "传统相机 vs v2e事件相机 对比报告"
        elif mode == 'etram':
            label_left = "伪彩色事件帧"
            label_right = "eTraM真实事件"
            title = "eTraM真实事件数据 检测报告"
        else:  # video
            label_left = "传统相机"
            label_right = "事件相机"
            title = "事件相机 vs 传统相机 对比报告"

        # 判断优势方向
        count_pct = abs(metrics['count_ratio'] - 1) * 100
        count_arrow = "↑" if metrics['count_ratio'] > 1 else "↓"

        conf_pct = abs(metrics['conf_improvement'])
        conf_arrow = "↑" if metrics['conf_improvement'] > 0 else "↓"

        stability_advantage = label_right if metrics['event_stability'] > metrics['rgb_stability'] else label_left

        # 生成关键指标总结
        key_findings = []
        if metrics['count_ratio'] > 1.1:
            key_findings.append(f"✓ {label_right}检测数量多 {count_pct:.1f}%")
        elif metrics['count_ratio'] < 0.9:
            key_findings.append(f"✗ {label_left}检测数量多 {count_pct:.1f}%")

        if metrics['conf_improvement'] > 5:
            key_findings.append(f"✓ {label_right}置信度高 {conf_pct:.1f}%")
        elif metrics['conf_improvement'] < -5:
            key_findings.append(f"✗ {label_left}置信度高 {conf_pct:.1f}%")

        if metrics['event_stability'] > metrics['rgb_stability'] * 1.1:
            key_findings.append(f"✓ {label_right}检测更稳定")

        findings_text = "\n".join(key_findings) if key_findings else "• 两者性能相近"

        report = f"""
{'='*55}
        {title}
{'='*55}

 记录帧数: {metrics['frame_count']}帧

{'─'*55}
 【关键发现】
{findings_text}
{'─'*55}

┌───────────────────────────────────────────────────────┐
│  【检测性能】                                           │
│    {label_left}平均检测: {metrics['rgb_avg_count']:.1f} 个/帧                    │
│    {label_right}平均检测: {metrics['event_avg_count']:.1f} 个/帧 {count_arrow}{count_pct:.1f}%                │
│    检测数量比: {metrics['count_ratio']:.2f}                           │
└───────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────┐
│  【置信度】                                             │
│    {label_left}平均置信度: {metrics['rgb_avg_conf']:.3f}                       │
│    {label_right}平均置信度: {metrics['event_avg_conf']:.3f} {conf_arrow}{conf_pct:.1f}%                  │
└───────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────┐
│  【检测稳定性】                                         │
│    {label_left}稳定性: {metrics['rgb_stability']:.3f}                          │
│    {label_right}稳定性: {metrics['event_stability']:.3f}                          │
│    结论: {stability_advantage}检测更稳定                           │
└───────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────┐
│  【综合优势评分】                                       │
│    {label_right}综合优势评分: {metrics['advantage_score']:.2f}                       │
│    评分 > 1 表示{label_right}有优势                          │
└───────────────────────────────────────────────────────┘

{'='*55}
 结论: {label_right}在{self._get_conclusion(metrics, label_left, label_right)}
{'='*55}
"""
        return report

    def _get_conclusion(self, metrics, label_left="传统相机", label_right="事件相机"):
        """根据指标生成结论"""
        advantages = []

        if metrics['count_ratio'] > 1.1:
            advantages.append("检测数量")
        elif metrics['count_ratio'] < 0.9:
            pass  # 左侧在检测数量上有优势

        if metrics['conf_improvement'] > 5:
            advantages.append("检测置信度")

        if metrics['event_stability'] > metrics['rgb_stability'] * 1.1:
            advantages.append("检测稳定性")

        if not advantages:
            return f"各项指标上与{label_left}表现相当"

        return "、".join(advantages) + "上表现更优"

    def generate_charts(self, output_dir, metrics=None, mode='video'):
        """生成对比图表

        Args:
            output_dir: 输出目录
            metrics: 预计算的指标
            mode: 当前模式

        Returns:
            str: 生成的图表文件路径
        """
        if metrics is None:
            metrics = self.calculate_metrics()

        if metrics is None:
            return None

        # 根据模式确定标签
        if mode == 'compare':
            label_left, label_right = "Self-dev Algorithm", "v2e Algorithm"
            chart_title = "Self-dev vs v2e Algorithm Comparison"
        elif mode == 'v2e':
            label_left, label_right = "Traditional Camera", "v2e Event Camera"
            chart_title = "Traditional Camera vs v2e Event Camera"
        elif mode == 'etram':
            label_left, label_right = "Pseudo-color Frame", "eTraM Real Event"
            chart_title = "eTraM Real Event Data Detection"
        else:
            label_left, label_right = "Traditional Camera", "Event Camera"
            chart_title = "Event Camera vs Traditional Camera Comparison"

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 创建2x2子图
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(chart_title, fontsize=16, fontweight='bold')

        # 1. 检测数量对比（折线图）
        ax1 = axes[0, 0]
        frames = metrics['frame_indices']
        ax1.plot(frames, metrics['rgb_counts'], label=label_left, color='#FF6B6B', linewidth=1.5, alpha=0.8)
        ax1.plot(frames, metrics['event_counts'], label=label_right, color='#4ECDC4', linewidth=1.5, alpha=0.8)
        ax1.fill_between(frames, metrics['rgb_counts'], alpha=0.2, color='#FF6B6B')
        ax1.fill_between(frames, metrics['event_counts'], alpha=0.2, color='#4ECDC4')
        ax1.set_xlabel('Frame Index')
        ax1.set_ylabel('Detection Count')
        ax1.set_title('Detection Count per Frame')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 置信度分布（箱线图）
        ax2 = axes[0, 1]
        conf_data = []
        conf_labels = []
        if metrics['rgb_confs']:
            conf_data.append(metrics['rgb_confs'])
            conf_labels.append(label_left.replace(' ', '\n'))
        if metrics['event_confs']:
            conf_data.append(metrics['event_confs'])
            conf_labels.append(label_right.replace(' ', '\n'))

        if conf_data:
            bp = ax2.boxplot(conf_data, labels=conf_labels, patch_artist=True)
            colors = ['#FF6B6B', '#4ECDC4']
            for patch, color in zip(bp['boxes'], colors[:len(conf_data)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
        ax2.set_ylabel('Confidence Score')
        ax2.set_title('Confidence Distribution')
        ax2.grid(True, alpha=0.3, axis='y')

        # 3. 检测稳定性（柱状图）
        ax3 = axes[1, 0]
        x = np.arange(2)
        width = 0.35
        stability_values = [metrics['rgb_stability'], metrics['event_stability']]
        bars = ax3.bar(x, stability_values, width, color=['#FF6B6B', '#4ECDC4'], alpha=0.8)
        ax3.set_ylabel('Stability Score')
        ax3.set_title('Detection Stability')
        ax3.set_xticks(x)
        ax3.set_xticklabels([label_left, label_right])
        ax3.set_ylim(0, 1.1)
        ax3.grid(True, alpha=0.3, axis='y')

        # 在柱子上显示数值
        for bar, val in zip(bars, stability_values):
            ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

        # 4. 综合优势雷达图
        ax4 = axes[1, 1]
        categories = ['Detection\nCount', 'Confidence', 'Stability']
        rgb_scores = [
            1.0,  # 基准
            metrics['rgb_avg_conf'] / max(metrics['event_avg_conf'], 0.001),
            metrics['rgb_stability']
        ]
        event_scores = [
            metrics['count_ratio'],
            metrics['event_avg_conf'] / max(metrics['rgb_avg_conf'], 0.001),
            metrics['event_stability']
        ]

        # 归一化到0-2范围
        max_score = max(max(rgb_scores), max(event_scores))
        rgb_scores = [s / max_score * 2 for s in rgb_scores]
        event_scores = [s / max_score * 2 for s in event_scores]

        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        rgb_scores += rgb_scores[:1]
        event_scores += event_scores[:1]

        ax4 = fig.add_subplot(2, 2, 4, polar=True)
        ax4.plot(angles, rgb_scores, 'o-', color='#FF6B6B', linewidth=2, label=label_left)
        ax4.fill(angles, rgb_scores, alpha=0.15, color='#FF6B6B')
        ax4.plot(angles, event_scores, 'o-', color='#4ECDC4', linewidth=2, label=label_right)
        ax4.fill(angles, event_scores, alpha=0.15, color='#4ECDC4')
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(categories)
        ax4.set_title('Performance Radar')
        ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

        plt.tight_layout()

        # 保存图表
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        chart_path = output_dir / f"comparison_{timestamp}.png"
        fig.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        return str(chart_path)

    def export_to_csv(self, output_dir, metrics=None):
        """导出指标到CSV

        Args:
            output_dir: 输出目录
            metrics: 预计算的指标

        Returns:
            str: 生成的CSV文件路径
        """
        if metrics is None:
            metrics = self.calculate_metrics()

        if metrics is None:
            return None

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 创建汇总数据
        summary_data = {
            'Metric': [
                'Total Frames',
                'Traditional Camera Avg Detection',
                'Event Camera Avg Detection',
                'Detection Count Ratio',
                'Traditional Camera Avg Confidence',
                'Event Camera Avg Confidence',
                'Confidence Improvement (%)',
                'Traditional Camera Stability',
                'Event Camera Stability',
                'Advantage Score'
            ],
            'Value': [
                metrics['frame_count'],
                metrics['rgb_avg_count'],
                metrics['event_avg_count'],
                metrics['count_ratio'],
                metrics['rgb_avg_conf'],
                metrics['event_avg_conf'],
                metrics['conf_improvement'],
                metrics['rgb_stability'],
                metrics['event_stability'],
                metrics['advantage_score']
            ]
        }

        summary_df = pd.DataFrame(summary_data)

        # 创建逐帧数据
        frame_data = pd.DataFrame(self.frames)

        # 保存
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        summary_path = output_dir / f"metrics_summary_{timestamp}.csv"
        summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')

        frame_path = output_dir / f"metrics_frames_{timestamp}.csv"
        frame_data.to_csv(frame_path, index=False, encoding='utf-8-sig')

        return str(summary_path)

    def export_report_to_txt(self, output_dir, report_text=None):
        """导出文本报告到文件

        Args:
            output_dir: 输出目录
            report_text: 报告文本

        Returns:
            str: 生成的报告文件路径
        """
        if report_text is None:
            report_text = self.generate_report_text()

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = output_dir / f"report_{timestamp}.txt"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        return str(report_path)

    def generate_inline_chart(self, metrics=None, mode='video'):
        """生成可在文本框中显示的 ASCII 图表

        Args:
            metrics: 预计算的指标
            mode: 当前模式

        Returns:
            str: ASCII 格式的图表
        """
        if metrics is None:
            metrics = self.calculate_metrics()

        if metrics is None:
            return ""

        # 根据模式确定标签
        if mode == 'compare':
            label_left, label_right = "自研算法", "v2e算法"
        elif mode == 'v2e':
            label_left, label_right = "传统相机", "v2e事件相机"
        elif mode == 'etram':
            label_left, label_right = "伪彩色帧", "eTraM事件"
        else:
            label_left, label_right = "传统相机", "事件相机"

        # 计算柱状图的最大宽度
        max_width = 30

        # 检测数量柱状图
        rgb_count = metrics['rgb_avg_count']
        event_count = metrics['event_avg_count']
        max_count = max(rgb_count, event_count, 0.001)

        rgb_bar_len = int(rgb_count / max_count * max_width)
        event_bar_len = int(event_count / max_count * max_width)

        # 置信度柱状图
        rgb_conf = metrics['rgb_avg_conf']
        event_conf = metrics['event_avg_conf']
        max_conf = max(rgb_conf, event_conf, 0.001)

        rgb_conf_bar_len = int(rgb_conf / max_conf * max_width)
        event_conf_bar_len = int(event_conf / max_conf * max_width)

        # 稳定性柱状图
        rgb_stab = metrics['rgb_stability']
        event_stab = metrics['event_stability']

        rgb_stab_bar_len = int(rgb_stab * max_width)
        event_stab_bar_len = int(event_stab * max_width)

        # 动态标签宽度（中文占2字符宽度）
        def pad_label(label, width=10):
            return label.ljust(width)

        chart = f"""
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
        return chart

    def generate_mini_chart_png(self, output_dir, metrics=None, mode='video'):
        """生成小型对比图表（用于内嵌显示）

        Args:
            output_dir: 输出目录
            metrics: 预计算的指标
            mode: 当前模式

        Returns:
            str: 生成的图表文件路径
        """
        if metrics is None:
            metrics = self.calculate_metrics()

        if metrics is None:
            return None

        # 根据模式确定标签
        if mode == 'compare':
            label_left, label_right = "Self-dev", "v2e"
        elif mode == 'v2e':
            label_left, label_right = "RGB", "v2e Event"
        elif mode == 'etram':
            label_left, label_right = "Pseudo", "eTraM"
        else:
            label_left, label_right = "RGB", "Event"

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 创建小型图表
        fig, axes = plt.subplots(1, 3, figsize=(12, 3))

        # 1. 检测数量对比柱状图
        ax1 = axes[0]
        x = np.arange(2)
        count_values = [metrics['rgb_avg_count'], metrics['event_avg_count']]
        bars = ax1.bar(x, count_values, color=['#FF6B6B', '#4ECDC4'], alpha=0.8)
        ax1.set_ylabel('Avg Count')
        ax1.set_title('Detection Count')
        ax1.set_xticks(x)
        ax1.set_xticklabels([label_left, label_right])
        ax1.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, count_values):
            ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                    f'{val:.1f}', ha='center', va='bottom', fontweight='bold')

        # 2. 置信度对比柱状图
        ax2 = axes[1]
        conf_values = [metrics['rgb_avg_conf'], metrics['event_avg_conf']]
        bars = ax2.bar(x, conf_values, color=['#FF6B6B', '#4ECDC4'], alpha=0.8)
        ax2.set_ylabel('Avg Confidence')
        ax2.set_title('Confidence')
        ax2.set_xticks(x)
        ax2.set_xticklabels([label_left, label_right])
        ax2.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, conf_values):
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

        # 3. 稳定性对比柱状图
        ax3 = axes[2]
        stab_values = [metrics['rgb_stability'], metrics['event_stability']]
        bars = ax3.bar(x, stab_values, color=['#FF6B6B', '#4ECDC4'], alpha=0.8)
        ax3.set_ylabel('Stability')
        ax3.set_title('Stability')
        ax3.set_xticks(x)
        ax3.set_xticklabels([label_left, label_right])
        ax3.set_ylim(0, 1.1)
        ax3.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, stab_values):
            ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()

        # 保存图表
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        chart_path = output_dir / f"mini_chart_{timestamp}.png"
        fig.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        return str(chart_path)
