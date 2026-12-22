"""Trains the chosen model on all training rows, writes submission.csv and, when the answer is known, the study.

python -m analysis.run data/rais
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analysis import features, models
from analysis.dataset import Data, load
from analysis.experiments import ROOT, folds

CHOSEN = ("2_trees", "7_xgboost")
FITTED = {"2_trees": models.lightgbm(), "7_xgboost": models.xgboost()}
LABEL = {"pay": "Pay", "age": "Age", "schooling": "Schooling", "hours": "Hours", "tenure": "Tenure", "sex": "Sex", "race": "Race",
         "occupation": "Occupation", "city": "City", "industry": "Industry", "legal_nature": "Type of company",
         "small_company_tax": "Small company", "disability": "Disability", "nationality": "Nationality", "contract": "Contract", "state": "State",
         "pay_vs_job": "Pay against the same job", "pay_vs_employer": "Pay against similar companies"}


def predict(data: Data) -> dict[str, np.ndarray]:
    columns = [c for c in data.test if c != data.key]
    out = {e: FITTED[e](data.train[columns], data.y.to_numpy(), data.test[columns], (data.numeric, data.categorical)) for e in CHOSEN}
    return out | {"8_blend": models.blend(*out.values())}


def interval(y: np.ndarray, p: np.ndarray, repeats: int = 200) -> list[float]:
    rng, n = np.random.default_rng(1), len(y)
    draws = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, n, n) for _ in range(repeats))]
    return [float(q) for q in np.quantile(draws, [0.025, 0.975])]


def top(y: np.ndarray, p: np.ndarray, share: float) -> dict:
    """Of the people with the highest risk, how many resigned, and what part of all resignations they are."""
    chosen = np.argsort(-p, kind="stable")[: int(len(p) * share)]
    return {"share": share, "resigned": float(y[chosen].mean()), "of_all": float(y[chosen].sum() / y.sum()), "times_average": float(y[chosen].mean() / y.mean())}


def example(listed: float, average: float, pay: float, months: int = 3, works: float = 0.1) -> dict:
    """Most that is worth spending on each person, if replacing someone costs some months of pay and one in ten talks works."""
    return {"pay": pay, "months": months, "works": works, "list": listed * works * months * pay, "random": average * works * months * pay}


def calibration(y: np.ndarray, p: np.ndarray, parts: int = 10) -> pd.DataFrame:
    g = pd.DataFrame({"part": pd.qcut(p, parts, labels=False), "predicted": p, "observed": y}).groupby("part")
    return g.agg(people=("observed", "size"), predicted=("predicted", "mean"), observed=("observed", "mean")).reset_index()


def influence(data: Data, sample: int = 20000) -> pd.Series:
    """Average size of the effect of each variable on the forecast (SHAP values of LightGBM), with the rates added to their column."""
    columns = [c for c in data.test if c != data.key]
    train, new = data.train[columns], data.test[columns].sample(sample, random_state=1)
    a, b = features.build(train, data.y.to_numpy(), new, data.numeric, data.categorical, pay=False, encode=False)
    p = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 100, "feature_fraction": 0.6, "lambda_l2": 5, "seed": 1, "verbosity": -1, "num_threads": 6}
    shap = lgb.train(p, lgb.Dataset(a, data.y), 400).predict(b, pred_contrib=True)[:, :-1]
    names = pd.Series([c.removeprefix("rate_").split("+")[0] if c.startswith("rate_") else c for c in a.columns])
    grouped = pd.DataFrame(shap.T).groupby(names.to_numpy()).sum().T
    return grouped.abs().mean().sort_values(ascending=False)


def rates(data: Data) -> pd.DataFrame:
    """Share that resigned by group, to describe the problem before any model."""
    t = data.train.assign(age_band=pd.cut(data.train.age, [15, 25, 30, 35, 40, 50, 100], labels=["up to 25", "26 to 30", "31 to 35", "36 to 40", "41 to 50", "over 50"]))
    middle = t.groupby(["occupation", "state"]).pay.transform("median")
    t["pay_band"] = pd.cut(t.pay / middle, [0, 0.6, 0.8, 1, 1.25, 1.6, np.inf], labels=["under 60%", "60% to 80%", "80% to 100%", "100% to 125%", "125% to 160%", "over 160%"])
    out = [t.groupby(c, observed=True)[data.target].agg(["size", "mean"]).rename_axis("group").reset_index().assign(variable=c) for c in ("tenure", "age_band", "pay_band", "state", "occupation")]
    return pd.concat(out)[["variable", "group", "size", "mean"]].rename(columns={"size": "people", "mean": "resigned"})


def study(data: Data, predictions: dict[str, np.ndarray], solution: pd.DataFrame) -> dict:
    y = solution.set_index(data.key)[data.target].reindex(data.test[data.key]).to_numpy()
    p, fold = predictions["8_blend"], folds(data)
    oof = models.blend(*(np.load(data.folder / "oof" / f"{e}.npy") for e in CHOSEN))
    inside = np.mean([roc_auc_score(data.y[fold == k], oof[fold == k]) for k in np.unique(fold)])
    low, high = interval(y, p)
    return {"rows": len(data.train) + len(data.test), "train": len(data.train), "test": len(data.test), "resigned": float(y.mean()), "auc_cv": float(inside), "auc_test": float(roc_auc_score(y, p)),
            "auc_low": low, "auc_high": high,
            "auc_parts": {e: float(roc_auc_score(y, v)) for e, v in predictions.items()}, "top": [top(y, p, s) for s in (0.05, 0.1, 0.2, 0.3)],
            "example": example(top(y, p, 0.1)["resigned"], y.mean(), data.train.pay.median())}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(float(x), 4) if isinstance(x, (float, np.floating)) else int(x) if isinstance(x, (int, np.integer)) else x


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    folder = a.parse_args().folder
    data = load(folder)
    predictions = predict(data)
    submission = pd.DataFrame({data.key: data.test[data.key], data.target: predictions["8_blend"]})
    submission.to_csv(folder / "submission.csv", index=False, float_format="%.6f")
    print(f"{folder / 'submission.csv'}: {len(submission):,} rows")
    if (folder / "solution.csv").exists():
        solution = pd.read_csv(folder / "solution.csv")
        n, results = study(data, predictions, solution), ROOT / "results"
        y = solution.set_index(data.key)[data.target].reindex(data.test[data.key]).to_numpy()
        (results / "numbers.json").write_text(json.dumps(rounded(n), indent=2) + "\n", encoding="utf-8", newline="\n")
        calibration(y, predictions["8_blend"]).to_csv(results / "calibration.csv", index=False, float_format="%.4f", lineterminator="\n")
        effect = influence(data)
        effect.rename(index=LABEL).rename_axis("variable").rename("effect").reset_index().to_csv(results / "influence.csv", index=False, float_format="%.4f", lineterminator="\n")
        rates(data).to_csv(results / "rates.csv", index=False, float_format="%.4f", lineterminator="\n")
        print(json.dumps(rounded(n)))


if __name__ == "__main__":
    main()
