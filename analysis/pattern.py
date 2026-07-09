import numpy as np
import cv2

from core.loader import load_image
from core.ellipse import fit_ellipse, compute_impact_angle, get_direction_vector, compute_tail_direction
from core.physics import (
    estimate_velocity,
    estimate_height,
    turbulence_index,
    estimate_viscosity,
    identify_liquid,
    compute_surface_tension_effect,
)


class PatternAnalyzer:
    def __init__(self, config):
        self.cfg = config

    def analyze(self, image_path):
        img = load_image(image_path)
        cfg = self.cfg

        pre = cfg["analysis"]["preprocessing"]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (pre["blur_ksize"], pre["blur_ksize"]), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, pre["adaptive_block"], pre["adaptive_c"]
        )

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        main_contour = contours[0]

        ellipse = fit_ellipse(main_contour)
        if ellipse is None:
            return None

        impact_angle = compute_impact_angle(ellipse["width"], ellipse["length"])
        direction = get_direction_vector(ellipse)
        tail_dir = compute_tail_direction(main_contour, ellipse, thresh)

        area = float(cv2.contourArea(main_contour))
        turb = turbulence_index(main_contour, ellipse)

        result = {
            "image": image_path,
            "ellipse": ellipse,
            "impact_angle_deg": impact_angle,
            "direction_2d": direction,
            "tail_direction": tail_dir,
            "area_px": area,
            "turbulence_index": turb,
        }

        if cfg["analysis"]["compute_velocity"]:
            liquid_visc = cfg["liquids"].get("blood", {}).get("viscosity", 0.004)
            result["velocity_m_s"] = estimate_velocity(
                ellipse["width"], ellipse["length"], impact_angle, liquid_visc
            )

        if cfg["analysis"]["compute_height"] and "velocity_m_s" in result:
            g = cfg["environment"]["gravity"]
            result["height_of_fall_m"] = estimate_height(result["velocity_m_s"], g)

        if cfg["analysis"]["compute_viscosity"]:
            result["estimated_viscosity_Pas"] = estimate_viscosity(
                turb, area, cfg["environment"]["surface_type"]
            )

        if cfg["analysis"]["compute_turbulence"]:
            result["surface_tension_circularity"] = compute_surface_tension_effect(main_contour)

        if cfg["analysis"]["identify_liquid"] and "estimated_viscosity_Pas" in result:
            est_dens = 1000
            result["probable_liquid"] = identify_liquid(
                result["estimated_viscosity_Pas"], est_dens, cfg.get("liquids", {})
            )

        result["num_satellite_stains"] = len(contours) - 1

        return result
