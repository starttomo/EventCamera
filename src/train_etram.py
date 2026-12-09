# src/train_etram.py
import os
from pathlib import Path
from ultralytics import YOLO

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['ULTRALYTICS_NO_AUTO_UPDATE'] = '1'

ROOT = Path(__file__).parent.parent
DATA_YAML = ROOT / "configs/etram.yaml"
MODELS_DIR = ROOT / "models"


def train_event_model():
    # ====================== 1. 使用本地模型（不再重复下载） ======================
    model_path = MODELS_DIR / "yolo26s.pt"

    if model_path.exists():
        print(f"✅ 使用本地模型: {model_path}")
        model = YOLO(str(model_path))
    else:
        print("⚠️ 本地未找到 yolo26s.pt，正在下载...")
        model = YOLO("yolo26s.pt")  # 只有本地没有时才下载

    # ====================== 2. 强制把结果保存到项目根目录的 runs/ ======================
    project_dir = ROOT / "runs/detect"
    project_dir.mkdir(parents=True, exist_ok=True)

    if not DATA_YAML.exists():
        DATA_YAML.parent.mkdir(parents=True, exist_ok=True)
        DATA_YAML.write_text("""path: data/processed/etram
train: images/train
val: images/val
nc: 8
names: ['Pedestrian', 'Car', 'Bicycle', 'Bus', 'Motorbike', 'Truck', 'Tram', 'Wheelchair']
""")
        print("✅ 已自动创建 etram.yaml")

    print(f"🚀 开始训练 | 项目路径: {ROOT}")
    print(f"📁 结果将保存至: {project_dir}")

    model.train(
        data=str(DATA_YAML),
        epochs=100,  # 可根据时间调整
        imgsz=640,
        batch=8,  # 你的3060建议 8~12
        device=0,
        name="etram_event_yolo_full_v2",  # 训练名称
        project=str(project_dir),  # 关键：指定保存路径
        pretrained=True,
        optimizer='AdamW',
        augment=True,
        amp=True,
        patience=25,
        exist_ok=True,
        workers=6,
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )

    best_pt = project_dir / "etram_event_yolo_full_v2/weights/best.pt"
    print(f"\n🏆 训练完成！最佳权重: {best_pt}")
    print(f"📊 查看训练曲线: {project_dir}/etram_event_yolo_full_v2/results.csv")


if __name__ == "__main__":
    train_event_model()