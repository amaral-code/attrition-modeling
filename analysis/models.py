"""Models. Each one receives training rows and new rows and returns probabilities."""

from collections.abc import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from analysis import features

Columns = tuple[list[str], list[str]]  # numeric, categorical


def base_rate(train: pd.DataFrame, y: np.ndarray, new: pd.DataFrame, columns: Columns) -> np.ndarray:
    return np.full(len(new), y.mean())


def logistic(train: pd.DataFrame, y: np.ndarray, new: pd.DataFrame, columns: Columns) -> np.ndarray:
    numeric, categorical = columns
    middle = train[numeric].astype(float).median()
    a, b = (d[categorical].astype(str).join(d[numeric].astype(float).fillna(middle)) for d in (train, new))
    prepare = make_column_transformer((OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), categorical), (SplineTransformer(n_knots=6, knots="quantile"), numeric))
    return make_pipeline(prepare, LogisticRegression(max_iter=300, C=0.3)).fit(a, y).predict_proba(b)[:, 1]


def lightgbm(pay: bool = False, encode: bool = False, rounds: int = 700, **extra) -> Callable:
    def fit(train: pd.DataFrame, y: np.ndarray, new: pd.DataFrame, columns: Columns) -> np.ndarray:
        a, b = features.build(train, y, new, *columns, pay=pay, encode=encode)
        small = [c for c in columns[1] if train[c].nunique() <= 100]
        p = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 100, "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5,
             "seed": 1, "verbosity": -1, "num_threads": 6, "deterministic": True} | extra
        return lgb.train(p, lgb.Dataset(a, y, categorical_feature=small), rounds).predict(b)
    return fit


def xgboost(rounds: int = 700, **extra) -> Callable:
    def fit(train: pd.DataFrame, y: np.ndarray, new: pd.DataFrame, columns: Columns) -> np.ndarray:
        a, b = features.build(train, y, new, *columns, pay=False)
        p = {"objective": "binary:logistic", "eta": 0.04, "max_depth": 7, "min_child_weight": 30, "subsample": 0.8, "colsample_bytree": 0.5, "lambda": 5, "tree_method": "hist",
             "seed": 1, "nthread": 6} | extra
        return xgb.train(p, xgb.DMatrix(a, y), rounds).predict(xgb.DMatrix(b))
    return fit


def blend(*parts: np.ndarray) -> np.ndarray:
    """Average of the log-odds: keeps the ranking power and a scale of probability."""
    odds = [np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))) for p in parts]
    return 1 / (1 + np.exp(-np.mean(odds, axis=0)))
