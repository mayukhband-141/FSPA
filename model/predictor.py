import os
import numpy as np

from .features import features_to_array, extract_features_from_image, extract_features_from_result
from .train import load_model, LIQUID_CLASSES


class MLPredictor:
    def __init__(self, model_path="model/fspa_model.pkl"):
        self.model = load_model(model_path)
        if self.model is None:
            print(f"Model not found at {model_path}. Run train.py first.")
        self._cached_features = None

    def is_loaded(self):
        return self.model is not None

    def predict_from_features(self, feature_dict):
        if self.model is None:
            return None

        arr = features_to_array(feature_dict).reshape(1, -1)
        result = {}

        if "angle" in self.model:
            result["ml_angle_deg"] = float(self.model["angle"].predict(arr)[0])
        if "velocity" in self.model:
            result["ml_velocity_m_s"] = float(self.model["velocity"].predict(arr)[0])
        if "height" in self.model:
            result["ml_height_of_fall_m"] = float(self.model["height"].predict(arr)[0])
        if "viscosity" in self.model:
            result["ml_viscosity_Pas"] = float(self.model["viscosity"].predict(arr)[0])
        if "liquid" in self.model:
            liq_idx = self.model["liquid"].predict(arr)[0]
            result["ml_liquid"] = LIQUID_CLASSES[int(liq_idx)]
            probs = self.model["liquid"].predict_proba(arr)[0]
            result["ml_liquid_confidence"] = float(max(probs))

        return result

    def predict_from_result(self, result):
        if self.model is None:
            return result

        feats = extract_features_from_result(result)
        ml_results = self.predict_from_features(feats)
        if ml_results:
            result["ml"] = ml_results
        return result

    def predict_from_image(self, image_path):
        if self.model is None:
            return None

        feats = extract_features_from_image(image_path)
        if feats is None:
            return None

        self._cached_features = feats
        return self.predict_from_features(feats)

    def get_feature_importance(self, target="angle", top_n=10):
        if self.model is None or target not in self.model:
            return []

        model = self.model[target]
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            keys = self.model.get("feature_keys", [f"f{i}" for i in range(len(importances))])
            sorted_idx = np.argsort(importances)[::-1][:top_n]
            return [(keys[i], float(importances[i])) for i in sorted_idx]
        return []
