"""Writes the notebook for Kaggle: one file, no import from this repository, so it runs there as it is.

python notebook/build.py            writes notebook/attrition.ipynb
python notebook/build.py --run      also runs its code on data/rais, with fewer rows
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = [
    ("markdown", """# Employee attrition: a small, honest pipeline

**What you will find here**

1. A baseline first, so every gain has a reference.
2. Rates of the target by category, learned without looking at the row's own answer.
3. LightGBM and XGBoost in the same five folds, and an average of the two.
4. A rule to accept an idea: it must win in **every** fold.

I tested this pipeline on 772 thousand real records of technology workers in Brazil before bringing it here. Code, tests and diary: [github.com/amaral-code/attrition-modeling](https://github.com/amaral-code/attrition-modeling)."""),
    ("code", """import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.compose import make_column_transformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

root = Path(os.environ.get("DATA", "/kaggle/input"))
folder = next(p.parent for p in sorted(root.rglob("sample_submission.csv")))
train, test, sample = (pd.read_csv(folder / f"{n}.csv") for n in ("train", "test", "sample_submission"))
rows = int(os.environ.get("ROWS", len(train)))
train = train.head(rows)
key, target = sample.columns[:2]
if not pd.api.types.is_numeric_dtype(train[target]):
    train[target] = (train[target] == sorted(train[target].unique())[-1]).astype(int)
y = train[target].to_numpy()
columns = [c for c in test if c != key]
text = [c for c in columns if not pd.api.types.is_numeric_dtype(train[c])]
number = [c for c in columns if c not in text]
print(f"{len(train):,} rows to learn, {len(test):,} to predict, {y.mean():.1%} positive, {len(number)} numeric and {len(text)} text columns")"""),
    ("markdown", """## Are train and test alike?

If a model can tell the two files apart, the score in the folds will not match the leaderboard. An AUC near 0.5 is good news."""),
    ("code", """n = min(len(train), len(test), 50_000)
both = pd.concat([train[columns].sample(n, random_state=1), test[columns].sample(n, random_state=1)], ignore_index=True)
both[text] = both[text].astype("category")
where = np.r_[np.zeros(n), np.ones(n)]
cv = lgb.cv({"objective": "binary", "metric": "auc", "verbosity": -1, "seed": 1}, lgb.Dataset(both, where), 50, nfold=3)
print(f"train against test: AUC {cv['valid auc-mean'][-1]:.3f}")"""),
    ("markdown", """## The folds and the rule

All ideas use the same folds. The difference between two ideas is then much more stable than each score."""),
    ("code", """fold = np.empty(len(train), int)
for k, (_, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y)):
    fold[valid] = k

def by_fold(p):
    return np.array([roc_auc_score(y[fold == k], p[fold == k]) for k in range(5)])

def compare(name, p, reference=None):
    auc = by_fold(p)
    line = f"{name:10} AUC {auc.mean():.5f} (sd {auc.std(ddof=1):.5f})"
    if reference is not None:
        gain = auc - by_fold(reference)
        line += f"  gain {gain.mean():+.5f}, wins in {(gain > 0).sum()} of 5 folds"
    print(line)"""),
    ("markdown", """## Rates by category, without leakage

The rate of a category is a strong feature, and an easy way to cheat without noticing. For the rows used to learn, each rate comes from the *other* parts of the training data. Small groups are pulled towards the average."""),
    ("code", """def rates(k, answer, new, smooth=50):
    g = pd.DataFrame({"k": k.to_numpy(), "y": answer}).groupby("k").y.agg(["sum", "size"])
    return new.map((g["sum"] + smooth * answer.mean()) / (g["size"] + smooth)).fillna(answer.mean()).to_numpy()

def features(a, answer, b):
    xa, xb = a[number].astype(float).copy(), b[number].astype(float).copy()
    part = np.random.default_rng(7).integers(0, 5, len(a))
    for c in text:
        codes = {v: i for i, v in enumerate(a[c].value_counts().index)}
        xa[c], xb[c] = a[c].map(codes).fillna(len(codes)).astype(int), b[c].map(codes).fillna(len(codes)).astype(int)
        own = np.empty(len(a))
        for p in range(5):
            own[part == p] = rates(a[c][part != p].astype(str), answer[part != p], a[c][part == p].astype(str))
        xa[f"rate_{c}"], xb[f"rate_{c}"] = own, rates(a[c].astype(str), answer, b[c].astype(str))
    return xa, xb"""),
    ("code", """def logistic(a, answer, b):
    middle = a[number].median()
    a, b = (d[text].astype(str).join(d[number].fillna(middle)) for d in (a, b))
    prepare = make_column_transformer((OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), text), (StandardScaler(), number))
    return make_pipeline(prepare, LogisticRegression(max_iter=300)).fit(a, answer).predict_proba(b)[:, 1]

def light(a, answer, b, rounds=700):
    xa, xb = features(a, answer, b)
    p = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 100, "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5, "seed": 1, "verbosity": -1}
    return lgb.train(p, lgb.Dataset(xa, answer), rounds).predict(xb)

def extreme(a, answer, b, rounds=700):
    xa, xb = features(a, answer, b)
    p = {"objective": "binary:logistic", "eta": 0.04, "max_depth": 7, "min_child_weight": 30, "subsample": 0.8, "colsample_bytree": 0.5, "lambda": 5, "tree_method": "hist", "seed": 1}
    return xgb.train(p, xgb.DMatrix(xa, answer), rounds).predict(xgb.DMatrix(xb))

def out_of_fold(model):
    p = np.empty(len(train))
    for k in range(5):
        p[fold == k] = model(train.loc[fold != k, columns], y[fold != k], train.loc[fold == k, columns])
    return p

def blend(*parts):
    odds = [np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))) for p in parts]
    return 1 / (1 + np.exp(-np.mean(odds, axis=0)))

base = out_of_fold(logistic)
compare("logistic", base)
a = out_of_fold(light)
compare("LightGBM", a, base)
b = out_of_fold(extreme)
compare("XGBoost", b, a)
compare("average", blend(a, b), a)"""),
    ("markdown", """## Submission

The final models learn from all rows. The score to expect is the one of the folds, not the best of many submissions."""),
    ("code", """final = blend(light(train[columns], y, test[columns]), extreme(train[columns], y, test[columns]))
sample[target] = final
sample.to_csv("submission.csv", index=False)
sample.head()"""),
    ("markdown", """## What I would try next

- Fold by employer, if the data has one: people of the same company are alike, and random folds may be too optimistic.
- Add the public dataset that inspired the synthetic one, only in the training part of each fold.
- Do **not** choose the weights of the average by the public leaderboard."""),
]


def notebook() -> dict:
    cells = []
    for i, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell-{i}", "metadata": {}, "source": text.splitlines(keepends=True)}
        cells.append(cell | ({"execution_count": None, "outputs": []} if kind == "code" else {}))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    (HERE / "attrition.ipynb").write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    if "--run" in sys.argv:
        scope: dict = {}
        for kind, text in CELLS:
            if kind == "code":
                exec(compile(text, "cell", "exec"), scope)  # noqa: S102 (our own cells)
