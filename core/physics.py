import numpy as np
import cv2


def estimate_velocity(width, length, angle_deg, liquid_viscosity=0.004):
    angle_rad = np.radians(angle_deg)
    stain_area = np.pi * (width / 2) * (length / 2)
    if angle_deg < 1:
        return 0.0
    cos_theta = np.cos(angle_rad)
    velocity = np.sqrt(stain_area / (cos_theta + 0.01)) * 0.15
    return round(float(velocity), 3)


def estimate_height(velocity, gravity=9.81):
    if velocity <= 0:
        return 0.0
    h = (velocity ** 2) / (2 * gravity)
    return round(float(h), 3)


def turbulence_index(contour, ellipse_result):
    if len(contour) < 5:
        return 0.0
    perimeter_raw = cv2.arcLength(contour, True)

    center = (int(ellipse_result["center"][0]), int(ellipse_result["center"][1]))
    axes = (int(ellipse_result["length"] / 2), int(ellipse_result["width"] / 2))
    angle = int(ellipse_result["raw_angle"])

    ellipse_pts = cv2.ellipse2Poly(center, axes, angle, 0, 360, 5)
    perimeter_smooth = cv2.arcLength(ellipse_pts, True)

    if perimeter_smooth == 0:
        return 0.0

    return round(float(perimeter_raw / perimeter_smooth), 4)


def estimate_viscosity(turbulence, stain_area, surface_type="drywall"):
    base_visc = 0.004
    if turbulence > 1.5:
        base_visc *= 1 + (turbulence - 1.5) * 0.5
    elif turbulence < 1.1:
        base_visc *= 0.6

    if surface_type == "glass":
        base_visc *= 1.2
    elif surface_type == "fabric":
        base_visc *= 1.5
    elif surface_type == "concrete":
        base_visc *= 0.8

    return round(base_visc, 6)


def identify_liquid(estimated_viscosity, estimated_density, liquids_db):
    if not liquids_db:
        return "unknown"

    best_match = None
    best_score = float("inf")

    for name, props in liquids_db.items():
        ref_visc = props.get("viscosity", 0.001)
        ref_dens = props.get("density", 1000)

        visc_diff = abs(np.log10(estimated_viscosity) - np.log10(ref_visc))
        dens_diff = abs(np.log10(estimated_density) - np.log10(ref_dens))
        score = visc_diff * 2 + dens_diff

        if score < best_score:
            best_score = score
            best_match = name

    return best_match


def compute_surface_tension_effect(stain_contour):
    if len(stain_contour) < 5:
        return 0.0
    area = cv2.contourArea(stain_contour)
    perimeter = cv2.arcLength(stain_contour, True)
    if perimeter == 0:
        return 0.0
    circularity = 4 * np.pi * area / (perimeter ** 2)
    return round(circularity, 4)
