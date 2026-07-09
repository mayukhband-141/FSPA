import os
import csv
import cv2
import numpy as np
from model.features import extract_features_from_image


def scan_real_dataset(dataset_dir, label_csv=None):
    if label_csv and os.path.exists(label_csv):
        return _load_labeled_csv(label_csv)

    images = []
    for root, dirs, files in os.walk(dataset_dir):
        for f in files:
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                images.append(os.path.join(root, f))
    return images


def _load_labeled_csv(csv_path):
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def dataset_to_arrays(dataset, feature_keys, target_keys):
    X, y_dict = [], {k: [] for k in target_keys}
    for item in dataset:
        if isinstance(item, dict):
            feats = {k: float(item.get(k, 0)) for k in feature_keys}
            targets = {k: float(item.get(k, 0)) for k in target_keys}
        else:
            continue
        X.append([feats[k] for k in feature_keys])
        for k in target_keys:
            y_dict[k].append(targets[k])

    X = np.array(X)
    y = {k: np.array(v) for k, v in y_dict.items()}
    return X, y


def extract_features_batch(image_paths):
    all_feats = []
    valid_paths = []
    for path in image_paths:
        feats = extract_features_from_image(path)
        if feats is not None:
            all_feats.append(feats)
            valid_paths.append(path)
    return valid_paths, all_feats
