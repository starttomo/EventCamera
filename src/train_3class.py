# src/train_3class.py
import os
from pathlib import Path
import sys
from ultralytics import YOLO

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["ULTRALYTICS_NO_AUTO_UPDATE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import get_rgb_model_path

DATA_YAML = ROOT / "configs/datax.yaml"
DATASET_DIR = ROOT / "data/processed/etram_3class_multi_v2"


def _check_dataset_ready():
    train_dir = DATASET_DIR / "images/train"
    val_dir = DATASET_DIR / "images/val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"数据集目录不完整，请先运行 src/preprocess_etram.py：{DATASET_DIR}"
        )
    n_train = len(list(train_dir.glob("*.jpg")))
    n_val = len(list(val_dir.glob("*.jpg")))
    if n_train == 0 or n_val == 0:
        raise RuntimeError(
            f"数据集图像为空 (train={n_train}, val={n_val})，请先运行 src/preprocess_etram.py"
        )
    print(f"📊 数据集检查通过: train={n_train} 张, val={n_val} 张")


def train_3class_model():
    _check_dataset_ready()

    model_path = get_rgb_model_path()
    print(f"✅ 使用基础模型: {model_path}")
    model = YOLO(model_path)

    project_dir = ROOT / "runs/detect"
    project_dir.mkdir(parents=True, exist_ok=True)

    print(f"🚀 开始训练3类模型 | 项目路径: {ROOT}")
    print(f"📁 结果将保存至: {project_dir / 'etram_3class_v3_full'}")
    print(f"📊 数据配置: {DATA_YAML}")

    model.train(
        data=str(DATA_YAML),
        epochs=100,
        imgsz=640,
        batch=6,              # RTX 3060 6GB 建议 batch=4~6
        device=0,
        name="etram_3class_v3_full",
        project=str(project_dir),
        pretrained=True,
        optimizer="AdamW",
        augment=True,
        amp=True,
        patience=30,
        exist_ok=True,
        workers=4,
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # 禁用 HSV 色彩抖动：3通道事件图的 B/G/R 分别编码正事件/负事件/密度，
        # 色相与饱和度扰动会破坏极性与密度通道的物理语义。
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

    best_pt = project_dir / "etram_3class_v3_full/weights/best.pt"
    print(f"\n🏆 训练完成！最佳权重: {best_pt}")
    print(f"📊 查看训练曲线: {project_dir / 'etram_3class_v3_full/results.csv'}")


if __name__ == "__main__":
    train_3class_model()
