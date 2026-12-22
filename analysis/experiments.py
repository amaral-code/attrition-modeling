"""Runs the experiments and writes the log. An idea stays only if it beats the reference in the same folds.

python -m analysis.experiments data/rais                 all of them
python -m analysis.experiments data/rais --only 3_pay
"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from analysis import models
from analysis.dataset import Data, load

ROOT = Path(__file__).resolve().parents[1]
FOLDS, SEED = 5, 42
# name: (reference, idea, model). Blends are built from stored predictions.
EXPERIMENTS: dict[str, tuple[str | None, str, Callable | tuple]] = {
    "0_base_rate": (None, "Same probability for everybody. Checks that the measure gives 0.5.", models.base_rate),
    "1_logistic": ("0_base_rate", "A simple model that anyone can explain is already useful.", models.logistic),
    "2_trees": ("1_logistic", "Trees find combinations that the straight line misses.", models.lightgbm()),
    "3_pay": ("2_trees", "What matters is pay compared with the same job nearby, not pay alone.", models.lightgbm(pay=True)),
    "4_encoding": ("2_trees", "Cities, industries and jobs have different rates; the rate itself helps more than a code.", models.lightgbm(encode=True)),
    "5_deeper": ("2_trees", "Bigger trees and more rounds still have something to learn.", models.lightgbm(rounds=1200, num_leaves=127)),
    "6_slower": ("2_trees", "Smaller trees, slower and with more regularisation.", models.lightgbm(rounds=1600, learning_rate=0.02, num_leaves=31, min_data_in_leaf=200)),
    "7_xgboost": ("2_trees", "Another library, with rates by category, makes different mistakes.", models.xgboost()),
    "8_blend": ("2_trees", "Average of LightGBM and XGBoost.", ("2_trees", "7_xgboost")),
}


def folds(data: Data) -> np.ndarray:
    """Fold of each row, the same for every experiment."""
    out = np.empty(len(data.train), int)
    for k, (_, valid) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(data.train, data.y)):
        out[valid] = k
    return out


def out_of_fold(data: Data, model: Callable, fold: np.ndarray) -> np.ndarray:
    pred, y = np.empty(len(fold)), data.y.to_numpy()
    columns = [c for c in data.test if c != data.key]
    for k in np.unique(fold):
        fit, valid = fold != k, fold == k
        pred[valid] = model(data.train.loc[fit, columns].reset_index(drop=True), y[fit], data.train.loc[valid, columns].reset_index(drop=True), (data.numeric, data.categorical))
    return pred


def by_fold(y: np.ndarray, p: np.ndarray, fold: np.ndarray) -> np.ndarray:
    return np.array([roc_auc_score(y[fold == k], p[fold == k]) for k in np.unique(fold)])


def decide(new: np.ndarray, old: np.ndarray) -> tuple[float, float, str]:
    """Better in every fold, and by more than twice the standard error of the difference."""
    d = new - old
    error = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), error, "keep" if (d > 0).all() and d.mean() > 2 * error else "drop"


def employers(data: Data) -> np.ndarray:
    """The file does not name the company. City, industry and legal nature together are close to it."""
    return pd.util.hash_pandas_object(data.train[["city", "industry", "legal_nature"]].astype(str).agg("|".join, axis=1), index=False).to_numpy()


PERSONAL = ["sex", "race", "disability", "nationality", "age"]


def without(model: Callable, columns: list[str]) -> Callable:
    """The same model, blind to some columns."""
    def fit(train: pd.DataFrame, y: np.ndarray, new: pd.DataFrame, names: models.Columns) -> np.ndarray:
        kept = tuple([c for c in part if c not in columns] for part in names)
        return model(train.drop(columns=columns), y, new.drop(columns=columns), kept)
    return fit


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("--only", nargs="*", help="names of experiments; 'new_employers' and 'personal' for the two last checks")
    a = a.parse_args()
    data, name = load(a.folder), a.folder.name
    store, table = a.folder / "oof", ROOT / "results" / f"experiments_{name}.csv"
    store.mkdir(exist_ok=True)
    fold, y = folds(data), data.y.to_numpy()
    rows = pd.read_csv(table, dtype={"experiment": str}).to_dict("records") if table.exists() else []
    score = lambda e: by_fold(y, np.load(store / f"{e}.npy"), fold)  # noqa: E731
    for e, (reference, idea, model) in EXPERIMENTS.items():
        if a.only and e not in a.only:
            continue
        start = time.perf_counter()
        pred = models.blend(*(np.load(store / f"{m}.npy") for m in model)) if isinstance(model, tuple) else out_of_fold(data, model, fold)
        np.save(store / f"{e}.npy", pred)
        auc = score(e)
        gain, error, decision = decide(auc, score(reference)) if reference else (0.0, 0.0, "reference")
        rows = [r for r in rows if r["experiment"] != e] + [{"experiment": e, "idea": idea, "against": reference or "", "auc": auc.mean(), "sd": auc.std(ddof=1), "gain": gain, "error": error,
                                                               "decision": decision, "seconds": round(time.perf_counter() - start)}]
        print(f"{e:12} AUC {auc.mean():.5f}  gain {gain:+.5f} ± {error:.5f}  {decision}", flush=True)
        pd.DataFrame(rows).sort_values("experiment").to_csv(table, index=False, float_format="%.5f", lineterminator="\n")
    if "industry" in data.train and (not a.only or "new_employers" in a.only):  # would it work in a company it has never seen?
        group = np.empty(len(y), int)
        for k, (_, valid) in enumerate(GroupKFold(FOLDS).split(data.train, y, employers(data))):
            group[valid] = k
        auc = by_fold(y, out_of_fold(data, models.lightgbm(), group), group)
        (ROOT / "results" / f"new_employers_{name}.json").write_text(json.dumps({"auc": round(auc.mean(), 5), "sd": round(auc.std(ddof=1), 5)}) + "\n", encoding="utf-8", newline="\n")
        print(f"employers never seen: AUC {auc.mean():.5f}")
    if set(PERSONAL) <= set(data.train) and (not a.only or "personal" in a.only):  # what is the price of not using who the person is?
        blind = {"without_personal": PERSONAL, "without_personal_but_age": PERSONAL[:-1]}
        out = {k: round(float(by_fold(y, out_of_fold(data, without(models.lightgbm(), c), fold), fold).mean()), 5) for k, c in blind.items()}
        (ROOT / "results" / f"personal_{name}.json").write_text(json.dumps(out) + "\n", encoding="utf-8", newline="\n")
        print(out)


if __name__ == "__main__":
    main()
