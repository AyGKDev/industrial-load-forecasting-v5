"""Optional CPU ensemble with a small, fixed training budget."""

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .temporal import ANCHOR

HISTORY = 16
INPUTS = (ANCHOR, "observation_count", "age_minutes", "missing_load", "clock_sin", "clock_cos")


def sequences(features: pd.DataFrame, origins: pd.DatetimeIndex) -> np.ndarray:
    """Take the last 16 completed bins, including the issuance bin."""
    values = features.loc[:, list(INPUTS)].to_numpy()
    padding = np.full((HISTORY - 1, len(INPUTS)), np.nan)
    positions = features.index.get_indexer(origins)
    if (positions < 0).any():
        raise ValueError("Sequence origins must be on the feature grid.")
    offsets = positions[:, None] + np.arange(HISTORY)
    return np.vstack((padding, values))[offsets]


@dataclass
class NeuralEnsemble:
    members: list[Any]
    transformer: Pipeline
    residual_scale: float

    def transform(self, histories: np.ndarray) -> np.ndarray:
        width = histories.shape[-1]
        scaled = self.transformer.transform(histories.reshape(-1, width))
        return scaled.reshape(histories.shape).astype("float32")

    def predict(self, histories: np.ndarray) -> np.ndarray:
        data = self.transform(histories)
        predictions = [model(data, training=False).numpy() for model in self.members]
        return np.mean(predictions, axis=0) * self.residual_scale


def fit_ensemble(histories: np.ndarray, residuals: np.ndarray, seed: int) -> NeuralEnsemble:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Install the optional neural extra to use --lstm.") from exc

    tf.config.experimental.enable_op_determinism()
    transformer = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    transformer.fit(histories.reshape(-1, histories.shape[-1]))
    scale = max(float(np.std(residuals)), 1e-6)
    ensemble = NeuralEnsemble([], transformer, scale)
    data = ensemble.transform(histories)
    labels = (residuals / scale).astype("float32")
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1

    for member in range(2):
        member_seed = seed + member
        tf.keras.utils.set_random_seed(member_seed)
        training = tf.data.Dataset.from_tensor_slices((data, labels))
        training = training.shuffle(len(data), seed=member_seed).batch(64).with_options(options)
        with tf.device("/CPU:0"):
            model = tf.keras.Sequential(
                [
                    tf.keras.Input(shape=data.shape[1:]),
                    tf.keras.layers.LSTM(16),
                    tf.keras.layers.Dense(labels.shape[1]),
                ]
            )
            model.compile(optimizer="adam", loss="mse")
            model.fit(training, epochs=5, verbose=0)
        ensemble.members.append(model)
    return ensemble
