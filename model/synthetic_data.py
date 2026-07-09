import numpy as np
import pandas as pd


def generate_synthetic_dataset(n_samples=5000, seed=42):
    rng = np.random.RandomState(seed)
    rows = []

    liquids = [
        {"name": "blood", "density": 1060, "viscosity": 0.004, "surface_tension": 0.058},
        {"name": "water", "density": 998, "viscosity": 0.001, "surface_tension": 0.073},
        {"name": "oil", "density": 920, "viscosity": 0.084, "surface_tension": 0.032},
        {"name": "paint", "density": 1200, "viscosity": 0.8, "surface_tension": 0.025},
        {"name": "coffee", "density": 1000, "viscosity": 0.0012, "surface_tension": 0.055},
    ]

    for _ in range(n_samples):
        true_angle = rng.uniform(5, 85)
        angle_rad = np.radians(true_angle)

        stain_width = rng.uniform(20, 200)
        stain_length = stain_width / np.sin(angle_rad + rng.uniform(-0.02, 0.02))

        noise_w = rng.uniform(0.95, 1.05)
        noise_l = rng.uniform(0.95, 1.05)
        measured_width = stain_width * noise_w
        measured_length = stain_length * noise_l

        aspect_ratio = measured_width / measured_length
        if aspect_ratio > 1:
            aspect_ratio = 1.0

        measured_angle = float(np.degrees(np.arcsin(aspect_ratio)))

        area = np.pi * (measured_width / 2) * (measured_length / 2)
        perimeter = 2 * np.pi * np.sqrt((measured_width ** 2 + measured_length ** 2) / 8)
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0

        turb = rng.gamma(2, 0.2)
        solidity = rng.uniform(0.75, 0.98)

        liquid = liquids[rng.randint(0, len(liquids))]
        liq_visc = liquid["viscosity"]

        cos_theta = np.cos(angle_rad)
        velocity = np.sqrt(area / (cos_theta + 0.01)) * 0.15 * rng.uniform(0.8, 1.2)
        height = (velocity ** 2) / (2 * 9.81) * rng.uniform(0.9, 1.1)

        num_sat = int(max(0, rng.poisson(area * 0.002)))

        hue = rng.normal(5, 8) if liquid["name"] == "blood" else rng.normal(30, 20)
        sat = rng.uniform(30, 200)
        val = rng.uniform(50, 200)

        rows.append({
            "width": measured_width,
            "length": measured_length,
            "aspect_ratio": aspect_ratio,
            "area": area,
            "circularity": circularity,
            "solidity": solidity,
            "turbulence_index": turb,
            "num_satellites": num_sat,
            "mean_hue": hue,
            "mean_saturation": sat,
            "mean_value": val,
            "target_angle": measured_angle,
            "target_velocity": velocity,
            "target_height": height,
            "target_viscosity": liq_visc,
            "target_liquid": liquid["name"],
        })

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    df = generate_synthetic_dataset(5000)
    print(f"Generated {len(df)} synthetic samples")
    print(df.describe())
    print(f"\nLiquid distribution:\n{df['target_liquid'].value_counts()}")
    df.to_csv("synthetic_training_data.csv", index=False)
    print("Saved to synthetic_training_data.csv")
