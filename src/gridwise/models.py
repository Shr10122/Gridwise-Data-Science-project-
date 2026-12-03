"""Forecasting models: baselines, gradient boosting, conformalized quantiles."""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from . import config as C
from .features import CATEGORICAL

LGB_PARAMS = dict(
    n_estimators=800,
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=C.RANDOM_STATE,
    verbose=-1,
)


class SeasonalNaive:
    """Load one week ago (the classic utility benchmark)."""

    name = "seasonal_naive"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["lag_168"].to_numpy()


class RidgeBaseline:
    name = "ridge"

    def __init__(self):
        self.model = None

    def fit(self, X, y):
        num = [c for c in X.columns if c not in CATEGORICAL]
        pre = ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                ("num", StandardScaler(), num),
            ]
        )
        self.model = make_pipeline(pre, Ridge(alpha=1.0)).fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class LGBMPoint:
    name = "lightgbm"

    def __init__(self, **params):
        self.model = lgb.LGBMRegressor(**{**LGB_PARAMS, **params})

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def shap_values(self, X) -> pd.DataFrame:
        contrib = self.model.predict(X, pred_contrib=True)
        return pd.DataFrame(contrib[:, :-1], index=X.index, columns=X.columns)


@dataclass
class ConformalQuantileModel:
    """Conformalized Quantile Regression (Romano et al., 2019).

    Quantile models are trained on the earlier part of the data; the most recent
    `CALIBRATION_WEEKS` are used to measure how often the raw interval misses and
    widen (or shrink) it so coverage on new data matches the target level.
    """

    alpha: float = 0.10
    models: dict = field(default_factory=dict)
    q_hat: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series, cal_hours: int):
        X_tr, y_tr = X.iloc[:-cal_hours], y.iloc[:-cal_hours]
        X_cal, y_cal = X.iloc[-cal_hours:], y.iloc[-cal_hours:]
        lo_q, hi_q = self.alpha / 2, 1 - self.alpha / 2
        for q in (lo_q, 0.5, hi_q):
            m = lgb.LGBMRegressor(objective="quantile", alpha=q, **LGB_PARAMS)
            self.models[q] = m.fit(X_tr, y_tr)
        lo = self.models[lo_q].predict(X_cal)
        hi = self.models[hi_q].predict(X_cal)
        scores = np.maximum(lo - y_cal.to_numpy(), y_cal.to_numpy() - hi)
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_interval(self, X: pd.DataFrame) -> pd.DataFrame:
        lo_q, hi_q = self.alpha / 2, 1 - self.alpha / 2
        lo = self.models[lo_q].predict(X) - self.q_hat
        hi = self.models[hi_q].predict(X) + self.q_hat
        med = self.models[0.5].predict(X)
        return pd.DataFrame(
            {"lower": np.minimum(lo, med), "median": med, "upper": np.maximum(hi, med)},
            index=X.index,
        )
