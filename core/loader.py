import os
import yaml
import cv2
import numpy as np


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def list_input_images(input_dir="inputs"):
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")
    files = sorted(os.listdir(input_dir))
    return [os.path.join(input_dir, f) for f in files if f.lower().endswith(exts)]


def ensure_dirs(paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)


def save_report(report, path):
    import json
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved: {path}")
