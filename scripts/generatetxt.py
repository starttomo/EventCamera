from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data/processed/etram_3class_multi_v2"


def generate_txt(split="train"):
    images_dir = DATA_ROOT / "images" / split
    txt_path = DATA_ROOT / f"{split}.txt"

    if not images_dir.exists():
        print(f"❌ 目录不存在: {images_dir}")
        return

    image_files = sorted(images_dir.glob("*.jpg"))
    print(f"找到 {len(image_files)} 张 {split} 图像")

    with open(txt_path, "w", encoding="utf-8") as f:
        for img in image_files:
            f.write(f"{img.resolve()}\n")

    print(f"✅ 生成 {txt_path} 完成！")


if __name__ == "__main__":
    generate_txt("train")
    generate_txt("val")
