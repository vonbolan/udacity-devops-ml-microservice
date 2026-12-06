"""Inference for the existing Boston housing model, from inert tree data."""

import gzip
import json

import numpy as np


class GradientBoostingPredictor:
    def __init__(self, data):
        self.n_features = data["n_features"]
        self.initial = data["initial"]
        self.learning_rate = data["learning_rate"]
        self.trees = []
        for tree in data["trees"]:
            left, right, feature, threshold, value = zip(*tree)
            self.trees.append(
                (
                    np.array(left, dtype=np.intp),
                    np.array(right, dtype=np.intp),
                    np.array(feature, dtype=np.intp),
                    np.array(threshold, dtype=np.float64),
                    np.array(value, dtype=np.float64),
                )
            )

    def predict(self, samples):
        # The original scikit-learn tree evaluator receives float32 features.
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 2 or samples.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} input features")
        if not np.isfinite(samples).all():
            raise ValueError("Prediction features must be finite")

        predictions = np.full(samples.shape[0], self.initial, dtype=np.float64)
        rows = np.arange(samples.shape[0])
        for left, right, feature, threshold, value in self.trees:
            node = np.zeros(samples.shape[0], dtype=np.intp)
            for _ in range(left.size):
                active = rows[left[node] != -1]
                if not active.size:
                    break
                branch = node[active]
                go_left = samples[active, feature[branch]] <= threshold[branch]
                node[active] = np.where(go_left, left[branch], right[branch])
            else:
                raise ValueError("Stored model contains an invalid tree")
            predictions += self.learning_rate * value[node]
        return predictions


def load_model(path):
    with gzip.open(path, "rt", encoding="utf-8") as model_file:
        return GradientBoostingPredictor(json.load(model_file))
