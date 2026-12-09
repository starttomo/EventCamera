import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent

def get_project_root():
    return ROOT

def resize_keep_aspect(img, target_height=460):
    """修复版：支持不同目标高度"""
    if img is None:
        return np.zeros((target_height, 820, 3), dtype=np.uint8)
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    scale = target_height / h
    new_w = int(w * scale)
    return cv2.resize(img, (new_w, target_height))