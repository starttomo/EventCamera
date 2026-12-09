from pathlib import Path
from typing import Optional
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# eTraM 3-class taxonomy and empirically verified 8-class -> 3-class mapping
# 8-class: 0=Pedestrian, 1=Car, 2=Bicycle, 3=Bus, 4=Motorbike, 5=Truck, 6=Tram, 7=Wheelchair
# 3-class: 0=pedestrian, 1=vehicle, 2=micromobility
ETRAM_CLASS_NAMES = {
    0: "pedestrian",
    1: "vehicle",
    2: "micromobility",
}

ETRAM_8_TO_3_MAPPING = {
    0: 0,  # Pedestrian -> pedestrian
    1: 1,  # Car -> vehicle
    2: 2,  # Bicycle -> micromobility
    3: 1,  # Bus -> vehicle
    4: 2,  # Motorbike -> micromobility
    5: 1,  # Truck -> vehicle
    6: 1,  # Tram -> vehicle
    7: 2,  # Wheelchair -> micromobility
}

# COCO class IDs corresponding to road traffic participants:
# 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
COCO_TRAFFIC_CLASS_IDS = [0, 1, 2, 3, 5, 7]


def get_project_root() -> Path:
    """Return the project root directory."""
    return ROOT


def get_event_model_path() -> Optional[Path]:
    """Return the best available trained event-camera YOLO checkpoint."""
    candidates = [
        ROOT / "runs/detect/etram_3class_v3_full/weights/best.pt",
        ROOT / "runs/detect/etram_3class_3060_multi_v2/weights/best.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def get_rgb_model_path() -> str:
    """Return the path to the local YOLOv8m RGB checkpoint, or fallback name."""
    candidates = [
        ROOT / "models/yolov8m.pt",
        ROOT / "yolov8m.pt",
        ROOT / "src/yolov8m.pt",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return "yolov8m.pt"


def resize_keep_aspect(img, target_height=460):
    """Resize image preserving aspect ratio to match target_height."""
    if img is None:
        return np.zeros((target_height, 820, 3), dtype=np.uint8)
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((target_height, 820, 3), dtype=np.uint8)
    scale = target_height / h
    new_w = max(1, int(w * scale))
    return cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_AREA)


def letterbox_resize(img, target_w=820, target_h=460):
    """Resize image preserving aspect ratio and pad to (target_h, target_w) with black borders."""
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    if img is None or img.size == 0:
        return canvas
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return canvas

    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas
