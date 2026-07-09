import numpy as np
import cv2

from core.ellipse import fit_ellipse, compute_impact_angle
from core.physics import turbulence_index, compute_surface_tension_effect


def extract_features_from_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    main_contour = contours[0]

    ellipse = fit_ellipse(main_contour)
    if ellipse is None:
        return None

    area = cv2.contourArea(main_contour)
    perimeter = cv2.arcLength(main_contour, True)
    hull = cv2.convexHull(main_contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0
    circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0

    turb = turbulence_index(main_contour, ellipse)
    angle = compute_impact_angle(ellipse["width"], ellipse["length"])

    features = {
        "width": ellipse["width"],
        "length": ellipse["length"],
        "aspect_ratio": ellipse["width"] / ellipse["length"] if ellipse["length"] > 0 else 0,
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "solidity": solidity,
        "turbulence_index": turb,
        "ellipse_angle": ellipse["raw_angle"],
        "num_satellites": len(contours) - 1,
    }

    if len(img.shape) == 3:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = thresh > 0
        if mask.any():
            features["mean_hue"] = float(np.mean(hsv[:, :, 0][mask]))
            features["mean_saturation"] = float(np.mean(hsv[:, :, 1][mask]))
            features["mean_value"] = float(np.mean(hsv[:, :, 2][mask]))
        else:
            features["mean_hue"] = 0
            features["mean_saturation"] = 0
            features["mean_value"] = 0
    else:
        features["mean_hue"] = 0
        features["mean_saturation"] = 0
        features["mean_value"] = 0

    return features


def extract_features_from_result(result):
    ellipse = result["ellipse"]
    feats = {
        "width": ellipse["width"],
        "length": ellipse["length"],
        "aspect_ratio": ellipse["width"] / ellipse["length"] if ellipse["length"] > 0 else 0,
        "area": result.get("area_px", 0),
        "turbulence_index": result.get("turbulence_index", 0),
        "num_satellites": result.get("num_satellite_stains", 0),
        "circularity": result.get("surface_tension_circularity", 0),
        "impact_angle": result.get("impact_angle_deg", 0),
    }
    return feats


def features_to_array(features_dict):
    keys = [
        "width", "length", "aspect_ratio", "area", "circularity",
        "solidity", "turbulence_index", "num_satellites",
        "mean_hue", "mean_saturation", "mean_value"
    ]
    return np.array([features_dict.get(k, 0) for k in keys])
