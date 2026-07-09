import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score, r2_score

from .synthetic_data import generate_synthetic_dataset


FEATURE_KEYS = [
    "width", "length", "aspect_ratio", "area", "circularity",
    "solidity", "turbulence_index", "num_satellites",
    "mean_hue", "mean_saturation", "mean_value",
]

LIQUID_CLASSES = ["blood", "water", "oil", "paint", "coffee"]


def train_model(n_samples=10000, test_size=0.2, seed=42):
    print(f"Generating {n_samples} synthetic training samples...")
    df = generate_synthetic_dataset(n_samples, seed)

    X = df[FEATURE_KEYS].values
    y_angle = df["target_angle"].values
    y_velocity = df["target_velocity"].values
    y_height = df["target_height"].values
    y_viscosity = df["target_viscosity"].values

    liquid_map = {name: i for i, name in enumerate(LIQUID_CLASSES)}
    y_liquid = df["target_liquid"].map(liquid_map).values

    X_train, X_test, y_angle_train, y_angle_test = train_test_split(
        X, y_angle, test_size=test_size, random_state=seed
    )
    _, _, y_vel_train, y_vel_test = train_test_split(
        X, y_velocity, test_size=test_size, random_state=seed
    )
    _, _, y_ht_train, y_ht_test = train_test_split(
        X, y_height, test_size=test_size, random_state=seed
    )
    _, _, y_vis_train, y_vis_test = train_test_split(
        X, y_viscosity, test_size=test_size, random_state=seed
    )
    _, _, y_liq_train, y_liq_test = train_test_split(
        X, y_liquid, test_size=test_size, random_state=seed
    )

    models = {}

    print("Training angle model...")
    models["angle"] = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=seed, n_jobs=-1)
    models["angle"].fit(X_train, y_angle_train)
    pred = models["angle"].predict(X_test)
    print(f"  Angle MAE: {mean_absolute_error(y_angle_test, pred):.3f} deg, R2: {r2_score(y_angle_test, pred):.3f}")

    print("Training velocity model...")
    models["velocity"] = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=seed, n_jobs=-1)
    models["velocity"].fit(X_train, y_vel_train)
    pred = models["velocity"].predict(X_test)
    print(f"  Velocity MAE: {mean_absolute_error(y_vel_test, pred):.3f} m/s, R2: {r2_score(y_vel_test, pred):.3f}")

    print("Training height model...")
    models["height"] = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=seed, n_jobs=-1)
    models["height"].fit(X_train, y_ht_train)
    pred = models["height"].predict(X_test)
    print(f"  Height MAE: {mean_absolute_error(y_ht_test, pred):.3f} m, R2: {r2_score(y_ht_test, pred):.3f}")

    print("Training viscosity model...")
    models["viscosity"] = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=seed, n_jobs=-1)
    models["viscosity"].fit(X_train, y_vis_train)
    pred = models["viscosity"].predict(X_test)
    print(f"  Viscosity MAE: {mean_absolute_error(y_vis_test, pred):.6f} Pa*s, R2: {r2_score(y_vis_test, pred):.3f}")

    print("Training liquid classifier...")
    models["liquid"] = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=seed, n_jobs=-1)
    models["liquid"].fit(X_train, y_liq_train)
    pred = models["liquid"].predict(X_test)
    print(f"  Liquid Accuracy: {accuracy_score(y_liq_test, pred):.3f}")

    models["liquid_classes"] = LIQUID_CLASSES
    models["feature_keys"] = FEATURE_KEYS

    return models


def save_model(models, path="model.pkl"):
    with open(path, "wb") as f:
        pickle.dump(models, f)
    print(f"Model saved to {path}")


def load_model(path="model.pkl"):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    models = train_model(10000)
    save_model(models, "fspa_model.pkl")
