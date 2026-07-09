import cv2
import numpy as np


def fit_ellipse(contour):
    if len(contour) < 5:
        return None
    ellipse = cv2.fitEllipse(contour)
    (cx, cy), (w, l), angle = ellipse
    if l == 0:
        l = 0.001
    width = min(w, l)
    length = max(w, l)
    return {
        "center": (float(cx), float(cy)),
        "width": float(width),
        "length": float(length),
        "raw_angle": float(angle),
    }


def compute_impact_angle(width, length):
    if length == 0:
        length = 0.001
    ratio = min(width / length, 1.0)
    angle_rad = np.arcsin(ratio)
    return float(np.degrees(angle_rad))


def get_direction_vector(ellipse_result):
    angle_deg = ellipse_result["raw_angle"]
    angle_rad = np.radians(angle_deg)
    dx = np.sin(angle_rad)
    dy = -np.cos(angle_rad)
    norm = np.sqrt(dx**2 + dy**2)
    if norm == 0:
        return [0.0, -1.0]
    return [float(dx / norm), float(dy / norm)]


def compute_tail_direction(contour, ellipse_result, thresh_img):
    h, w = thresh_img.shape
    cx, cy = ellipse_result["center"]
    cx, cy = int(cx), int(cy)

    angle_rad = np.radians(ellipse_result["raw_angle"])
    major_dir = np.array([np.sin(angle_rad), -np.cos(angle_rad)])

    best_tail_dir = None
    best_score = -1

    for sign in [1, -1]:
        dir_vec = major_dir * sign
        total_pixels = 0
        for step in range(1, max(h, w)):
            px = int(cx + dir_vec[0] * step * 3)
            py = int(cy + dir_vec[1] * step * 3)
            if not (0 <= px < w and 0 <= py < h):
                break
            if thresh_img[py, px] > 0:
                total_pixels += 1
            else:
                if step > 3:
                    break
        if total_pixels > best_score:
            best_score = total_pixels
            best_tail_dir = dir_vec

    if best_tail_dir is None:
        best_tail_dir = major_dir

    return best_tail_dir.tolist()
