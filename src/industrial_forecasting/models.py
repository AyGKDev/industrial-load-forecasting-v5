"""Small, fixed forecasting models for the synthetic benchmark."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .temporal import ANCHOR, HORIZONS


def persistence(features: pd.DataFrame) -> np.ndarray:
    """Repeat the latest observed quarter-hour mean at every horizon."""
    return np.repeat(features[[ANCHOR]].to_numpy(), len(HORIZONS), axis=1)


def fit_ridge(features: pd.DataFrame, residuals: np.ndarray):
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=10.0),
    )
    return model.fit(features, residuals)


@dataclass
class HorizonTrees:
    estimators: list[LGBMRegressor]

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.column_stack([estimator.predict(features) for estimator in self.estimators])


def fit_lightgbm(features: pd.DataFrame, residuals: np.ndarray, seed: int) -> HorizonTrees:
    estimators = []
    for target in residuals.T:
        estimator = LGBMRegressor(
            n_estimators=90,
            num_leaves=12,
            learning_rate=0.07,
            min_child_samples=30,
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        estimators.append(estimator.fit(features, target))
    return HorizonTrees(estimators)
