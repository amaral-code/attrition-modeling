"""Features. Everything learned from data is learned inside the training part of each fold."""

import numpy as np
import pandas as pd

PAIRS = [("occupation", "state"), ("industry", "state"), ("occupation", "city")]  # used only when the columns exist
SMOOTH = 50  # people a group needs before its own rate weighs half


class Codes:
    """Categories as integers, with the codes seen in training. New ones and rare ones share the last code."""

    def fit(self, d: pd.DataFrame, columns: list[str], least: int = 20) -> "Codes":
        self.maps = {}
        for c in columns:
            n = d[c].value_counts()
            self.maps[c] = {v: i for i, v in enumerate(n[n >= least].index)}
        return self

    def transform(self, d: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({c: d[c].map(m).fillna(len(m)).astype("int32") for c, m in self.maps.items()}, index=d.index)


def relative_pay(train: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """Pay against the median of the same job in the same state, and in the same industry and city: is there a better offer near?"""
    out = {}
    if {"pay", "hours"} <= set(train):
        rate = lambda x: x.pay / x.hours.clip(lower=10, upper=60)  # noqa: E731
        for name, by in {"pay_vs_job": ["occupation", "state"], "pay_vs_employer": ["industry", "city", "legal_nature"]}.items():
            if not set(by) <= set(train):
                continue
            g = train.assign(rate=rate(train)).groupby(by).rate.agg(["median", "size"])
            middle = d[by].merge(g[g["size"] >= 20]["median"].rename("m"), left_on=by, right_index=True, how="left").m
            out[name] = np.log(rate(d) / middle.to_numpy())
    return pd.DataFrame(out, index=d.index)


def keys(d: pd.DataFrame, categorical: list[str]) -> dict[str, pd.Series]:
    out = {c: d[c].astype(str) for c in categorical if d[c].nunique() > 10}
    return out | {f"{a}+{b}": d[a].astype(str) + "|" + d[b].astype(str) for a, b in PAIRS if a in d and b in d}


def rates(key: pd.Series, y: np.ndarray, new: pd.Series) -> np.ndarray:
    g = pd.DataFrame({"k": key.to_numpy(), "y": y}).groupby("k").y.agg(["sum", "size"])
    return new.map((g["sum"] + SMOOTH * y.mean()) / (g["size"] + SMOOTH)).fillna(y.mean()).to_numpy()


def target_encoding(train: pd.DataFrame, y: np.ndarray, d: pd.DataFrame, categorical: list[str], parts: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rate of the target by group. For training rows the rate comes from the other parts, so nobody sees their own answer."""
    part = np.random.default_rng(7).integers(0, parts, len(train))
    mine, theirs = keys(train, categorical), keys(d, categorical)
    a = pd.DataFrame(index=train.index)
    for name, k in mine.items():
        v = np.empty(len(train))
        for p in range(parts):
            v[part == p] = rates(k[part != p], y[part != p], k[part == p])
        a[f"rate_{name}"] = v
    return a, pd.DataFrame({f"rate_{name}": rates(mine[name], y, k) for name, k in theirs.items()}, index=d.index)


def build(train: pd.DataFrame, y: np.ndarray, d: pd.DataFrame, numeric: list[str], categorical: list[str], pay: bool = True, encode: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    codes = Codes().fit(train, categorical)
    a, b = [train[numeric].astype(float), codes.transform(train)], [d[numeric].astype(float), codes.transform(d)]
    if pay:
        a.append(relative_pay(train, train))
        b.append(relative_pay(train, d))
    if encode:
        for side, x in zip((a, b), target_encoding(train, y, d, categorical), strict=True):
            side.append(x)
    return pd.concat(a, axis=1), pd.concat(b, axis=1)
