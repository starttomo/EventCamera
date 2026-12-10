# src/train.py
"""
3 类 YOLOv8m 训练脚本：
- 默认配置适配笔记本 RTX 3060 6GB + 16GB RAM（防 OOM）
- 通过 --data / --project / --batch / --workers / --cache 参数可无缝切换至 Google Colab L4/A100 高速训练
"""

import argparse
import gc
import os
from pathlib import Path
import sys
import torch
from ultralytics import YOLO
import yaml

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["ULTRALYTICS_NO_AUTO_UPDATE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import get_rgb_model_path

DEFAULT_DATA_YAML = ROOT / "configs/dataset.yaml"
DEFAULT_PROJECT_DIR = ROOT / "runs/detect"


def _check_cuda_or_exit():
    if not torch.cuda.is_available():
        print("❌ 未检测到可用 CUDA GPU，已终止训练！")
        print("   本地请使用带 CUDA 的 Conda 环境启动：")
        print(r'   & "D:\condaAllin\envs\Torch\python.exe" src/train.py')
        sys.exit(1)

    name = torch.cuda.get_device_name(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    print(
        f"✅ CUDA 就绪: {name} | 可用显存: {free_bytes / (1024 ** 3):.2f} / "
        f"{total_bytes / (1024 ** 3):.2f} GB"
    )


def _check_dataset_ready(data_yaml: Path):
    if not data_yaml.exists():
        raise FileNotFoundError(f"数据集配置文件不存在: {data_yaml}")

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw_path = Path(cfg["path"])
    base_path = raw_path if raw_path.is_absolute() else (data_yaml.parent / raw_path).resolve()

    train_dir = base_path / cfg["train"]
    val_dir = base_path / cfg["val"]
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"数据集目录不完整 (train={train_dir}, val={val_dir})，请先运行 src/preprocess.py"
        )

    n_train = len(list(train_dir.glob("*.jpg")))
    n_val = len(list(val_dir.glob("*.jpg")))
    if n_train == 0 or n_val == 0:
        raise RuntimeError(f"数据集图像为空 (train={n_train}, val={n_val})，请先运行 src/preprocess.py")
    print(f"📊 数据集检查通过 ({base_path}): train={n_train} 张, val={n_val} 张")


def _cleanup_after_epoch(trainer):
    """每轮结束清理 Python 与 CUDA 缓存碎片，防止长时间训练内存缓慢爬升"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_args():
    parser = argparse.ArgumentParser(description="3类 YOLOv8m 训练脚本 (支持本地防 OOM 与 Colab 高速训练)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="数据集 YAML 配置")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT_DIR, help="训练输出根目录")
    parser.add_argument("--model", type=str, default=None, help="预训练或续训权重路径")
    parser.add_argument("--name", type=str, default="etram_3class_v3_full", help="训练输出子目录名")
    parser.add_argument("--epochs", type=int, default=60, help="训练轮数")
    parser.add_argument("--patience", type=int, default=20, help="早停耐心值")
    parser.add_argument("--batch", type=int, default=4, help="批大小（6GB显存建议4；L4建议16；A100建议32）")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader 进程数（本地16GB建议0~2；Colab建议4~8）")
    parser.add_argument("--imgsz", type=int, default=640, help="输入尺寸")
    parser.add_argument(
        "--cache",
        type=str,
        default="false",
        choices=["false", "ram", "disk"],
        help="数据集缓存策略（本地防OOM用 false；Colab 大内存可用 ram）",
    )
    parser.add_argument("--resume", action="store_true", help="从断点恢复训练")
    return parser.parse_args()


def main():
    args = parse_args()
    _check_cuda_or_exit()
    _check_dataset_ready(args.data.resolve())

    model_path = args.model or get_rgb_model_path()
    print(f"✅ 使用基础模型: {model_path}")
    model = YOLO(model_path)
    model.add_callback("on_train_epoch_end", _cleanup_after_epoch)

    project_dir = args.project
    project_dir.mkdir(parents=True, exist_ok=True)
    cache_val = False if args.cache == "false" else args.cache

    print(
        f"🚀 开始训练 | epochs={args.epochs}, batch={args.batch}, "
        f"workers={args.workers}, imgsz={args.imgsz}, cache={cache_val}, amp=True"
    )
    print(f"📁 结果目录: {project_dir / args.name}")

    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=cache_val,
        device=0,
        name=args.name,
        project=str(project_dir),
        pretrained=True,
        optimizer="AdamW",
        augment=True,
        amp=True,
        nbs=64,
        close_mosaic=10,
        patience=args.patience,
        exist_ok=True,
        resume=args.resume,
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # 禁用 HSV 色彩抖动，防止破坏 3 通道事件极性与密度语义
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
    )

    best_pt = project_dir / args.name / "weights/best.pt"
    print(f"\n🏆 训练完成！最佳权重: {best_pt}")
    print(f"📊 训练日志: {project_dir / args.name / 'results.csv'}")


if __name__ == "__main__":
    main()
