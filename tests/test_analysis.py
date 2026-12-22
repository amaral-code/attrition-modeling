"""The pipeline on small tables with known answers."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from analysis import experiments, features, models
from analysis.dataset import FormatError, load
from analysis.run import calibration, top


def table(n: int, seed: int) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "pay": r.lognormal(8, 0.5, n),
            "hours": 40,
            "age": r.integers(20, 60, n),
            "occupation": r.choice(["a", "b"], n),
            "state": r.choice(["35", "33"], n),
            "city": r.choice([f"c{i}" for i in range(30)], n),
        }
    )
    risk = 1.5 * (d.occupation == "a") - 0.05 * (d.age - 40) - 2
    return d.assign(left=(r.random(n) < 1 / (1 + np.exp(-risk))).astype(int))


@pytest.fixture
def folder(tmp_path):
    train, test = table(3000, 1).rename_axis("id").reset_index(), table(800, 2).rename_axis("id").reset_index()
    test["id"] += 3000
    train.to_csv(tmp_path / "train.csv", index=False)
    test.drop(columns="left").to_csv(tmp_path / "test.csv", index=False)
    test[["id"]].assign(left=0.5).to_csv(tmp_path / "sample_submission.csv", index=False)
    return tmp_path


def test_finds_target_and_columns(folder):
    d = load(folder)
    assert (d.key, d.target) == ("id", "left") and set(d.categorical) == {"occupation", "state", "city"} and "id" not in d.numeric


def test_yes_and_no_become_numbers(folder):
    t = pd.read_csv(folder / "train.csv")
    t.assign(left=t.left.map({0: "No", 1: "Yes"})).to_csv(folder / "train.csv", index=False)
    assert load(folder).y.tolist() == t.left.tolist()


def test_answer_in_test_stops(folder):
    t = pd.read_csv(folder / "test.csv")
    t.assign(left=0).to_csv(folder / "test.csv", index=False)
    with pytest.raises(FormatError):
        load(folder)


def test_encoding_does_not_show_the_own_answer():
    """Every row in a group of one: the rate must be the average of the others, never the row itself."""
    d = pd.DataFrame({"city": [f"c{i}" for i in range(400)]})
    y = np.random.default_rng(0).integers(0, 2, 400).astype(float)
    a, _ = features.target_encoding(d, y, d, ["city"])
    assert abs(roc_auc_score(y, a.rate_city) - 0.5) < 0.12


def test_encoding_with_noise_does_not_invent_skill(folder):
    d = load(folder)
    d.train["left"] = np.random.default_rng(3).permutation(d.train["left"].to_numpy())
    fold = experiments.folds(d)
    p = experiments.out_of_fold(d, models.lightgbm(rounds=30), fold)
    assert abs(experiments.by_fold(d.y.to_numpy(), p, fold).mean() - 0.5) < 0.04


@pytest.mark.parametrize("model", [models.logistic, models.lightgbm(rounds=60), models.xgboost(rounds=60)])
def test_models_find_the_signal(folder, model):
    d = load(folder)
    fold = experiments.folds(d)
    assert experiments.by_fold(d.y.to_numpy(), experiments.out_of_fold(d, model, fold), fold).mean() > 0.7


def test_relative_pay_uses_training_medians_only():
    train = pd.DataFrame({"pay": [4000.0] * 30, "hours": 40, "occupation": "a", "state": "35", "industry": "i", "city": "c", "legal_nature": "n"})
    new = train.head(1).assign(pay=8000.0)
    assert features.relative_pay(train, new).pay_vs_job.iloc[0] == pytest.approx(np.log(2))


def test_an_idea_must_win_in_every_fold():
    old = np.array([0.70, 0.71, 0.69, 0.70, 0.70])
    assert experiments.decide(old + 0.01, old)[2] == "keep"
    assert experiments.decide(old + [0.05, 0.05, 0.05, 0.05, -0.001], old)[2] == "drop"


def test_blend_keeps_equal_predictions():
    p = np.array([0.1, 0.5, 0.9])
    assert models.blend(p, p) == pytest.approx(p)


def test_top_of_the_list():
    y, p = np.array([1, 1, 0, 0, 0, 0, 0, 0, 1, 0]), np.linspace(1, 0, 10)
    t = top(y, p, 0.2)
    assert t["resigned"] == 1 and t["of_all"] == pytest.approx(2 / 3) and t["times_average"] == pytest.approx(1 / 0.3)
    assert calibration(y, p, 2).people.tolist() == [5, 5]
