from pathlib import Path

ROOT = Path("D:/PyProj_Allin/EventCamera")  # ← 改成你的项目根目录
DATA_ROOT = ROOT / "data/processed/etram_3class_multi_v2"


def generate_txt(split="train"):
    images_dir = DATA_ROOT / "images" / split
    txt_path = DATA_ROOT / f"{split}.txt"

    image_files = sorted(images_dir.glob("*.jpg"))
    print(f"找到 {len(image_files)} 张 {split} 图像")

    with open(txt_path, "w", encoding="utf-8") as f:
        for img in image_files:
            # 写入**绝对路径**（最稳）
            f.write(f"{img.absolute()}\n")

    print(f"✅ 生成 {txt_path} 完成！")


if __name__ == "__main__":
    generate_txt("train")
    generate_txt("val")