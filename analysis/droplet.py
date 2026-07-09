import numpy as np


class DropletPredictor:
    def __init__(self, config):
        self.cfg = config

    def predict(self):
        pred = self.cfg["prediction"]
        env = self.cfg["environment"]
        liquids = self.cfg.get("liquids", {})

        liq = liquids.get(pred["liquid_type"], {})
        liq_visc = liq.get("viscosity", 0.004)
        liq_dens = liq.get("density", 1000)
        liq_surf = liq.get("surface_tension", 0.058)

        volume_mL = pred["droplet_volume"]
        velocity = pred["droplet_velocity"]
        angle_deg = pred["impact_angle"]
        surface = pred["impact_surface"]

        vol_m3 = volume_mL * 1e-6
        droplet_radius = ((3 * vol_m3) / (4 * np.pi)) ** (1 / 3)
        droplet_diameter_m = 2 * droplet_radius
        droplet_diameter_mm = droplet_diameter_m * 1000

        angle_rad = np.radians(angle_deg)
        cos_theta = np.cos(angle_rad) if abs(np.cos(angle_rad)) > 0.01 else 0.01

        spread_factor = {
            "drywall": 3.5,
            "glass": 2.5,
            "wood": 3.0,
            "concrete": 2.8,
            "fabric": 4.0,
        }.get(surface, 3.0)

        stain_width_mm = droplet_diameter_mm * (1 + velocity * 0.02)
        stain_length_mm = stain_width_mm / (np.sin(angle_rad) + 0.01)

        if stain_length_mm < stain_width_mm:
            stain_length_mm = stain_width_mm * 1.1

        stain_area_mm2 = np.pi * (stain_width_mm / 2) * (stain_length_mm / 2)

        weber = (liq_dens * (velocity ** 2) * droplet_diameter_m) / liq_surf
        reynolds = (liq_dens * velocity * droplet_diameter_m) / liq_visc

        satellite_count = 0
        if weber > 100:
            satellite_count = int(weber / 50)
        satellite_count = min(satellite_count, 30)

        pattern = {
            "liquid_type": pred["liquid_type"],
            "droplet_volume_mL": volume_mL,
            "droplet_diameter_mm": round(droplet_diameter_mm, 3),
            "impact_velocity_m_s": velocity,
            "impact_angle_deg": angle_deg,
            "stain_width_mm": round(stain_width_mm, 2),
            "stain_length_mm": round(stain_length_mm, 2),
            "stain_area_mm2": round(stain_area_mm2, 2),
            "predicted_impact_angle_deg": round(
                float(np.degrees(np.arcsin(stain_width_mm / stain_length_mm))), 2
            ),
            "weber_number": round(weber, 1),
            "reynolds_number": round(reynolds, 1),
            "estimated_satellite_count": satellite_count,
            "surface": surface,
        }

        pattern["turbulence_expected"] = "high" if weber > 200 else "moderate" if weber > 80 else "low"
        pattern["edge_morphology"] = "smooth" if weber < 80 else "scalloped" if weber < 200 else "distorted"

        return pattern
