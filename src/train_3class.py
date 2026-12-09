# src/train_3class.py
import os
from pathlib import Path
from ultralytics import YOLO

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['ULTRALYTICS_NO_AUTO_UPDATE'] = '1'

ROOT = Path(__file__).parent.parent
DATA_YAML = ROOT / "configs/datax.yaml"  # 3类配置
MODELS_DIR = ROOT / "models"


def train_3class_model():
    # 使用yolov8m作为基础模型（效果更好）
    model_path = MODELS_DIR / "yolov8m.pt"

    if model_path.exists():
        print(f"✅ 使用本地模型: {model_path}")
        model = YOLO(str(model_path))
    else:
        print("⚠️ 本地未找到 yolov8m.pt，正在下载...")
        model = YOLO("yolov8m.pt")

    project_dir = ROOT / "runs/detect"
    project_dir.mkdir(parents=True, exist_ok=True)

    print(f"🚀 开始训练3类模型 | 项目路径: {ROOT}")
    print(f"📁 结果将保存至: {project_dir}")
    print(f"📊 数据配置: {DATA_YAML}")

    model.train(
        data=str(DATA_YAML),
        epochs=100,          # 训练100轮
        imgsz=640,
        batch=6,             # RTX 3060 用yolov8m建议batch=6
        device=0,            # GPU
        name="etram_3class_v3_full",  # 新训练名称
        project=str(project_dir),
        pretrained=True,
        optimizer='AdamW',
        augment=True,
        amp=True,            # 混合精度
        patience=30,         # 早停耐心值增加
        exist_ok=True,
        workers=4,
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # 数据增强参数
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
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
    print(f"📊 查看训练曲线: {project_dir}/etram_3class_v3_full/results.csv")


if __name__ == "__main__":
    train_3class_model()
