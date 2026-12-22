"""What is published must be what was calculated."""

import json
from pathlib import Path

import pandas as pd
import pytest

from dashboard.build import build
from notebook.build import CELLS, notebook

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
read = lambda name: json.loads((RESULTS / name).read_text(encoding="utf-8"))  # noqa: E731
N, NEW, PERSONAL = read("numbers.json"), read("new_employers_rais.json"), read("personal_rais.json")
LOG = pd.read_csv(RESULTS / "experiments_rais.csv").set_index("experiment")
RATES = pd.read_csv(RESULTS / "rates.csv", dtype=str).set_index(["variable", "group"]).resigned.astype(float)
README = (ROOT / "README.md").read_text(encoding="utf-8")
TEN = N["top"][1]


def test_dashboard_file_is_current():
    assert json.loads((ROOT / "dashboard/data.json").read_text(encoding="utf-8")) == json.loads(json.dumps(build()))


def test_notebook_file_is_current():
    assert json.loads((ROOT / "notebook/attrition.ipynb").read_text(encoding="utf-8")) == notebook()
    for kind, text in CELLS:
        if kind == "code":
            compile(text, "cell", "exec")


def test_test_set_agrees_with_the_folds():
    assert abs(N["auc_test"] - N["auc_cv"]) < 0.005


def test_forecast_is_a_probability():
    c = pd.read_csv(RESULTS / "calibration.csv")
    assert (c.predicted - c.observed).abs().max() < 0.005


def test_only_totals_are_published():
    assert not list(RESULTS.glob("*.parquet")) and all(len(pd.read_csv(f)) < 200 for f in RESULTS.glob("*.csv"))


@pytest.mark.parametrize(
    "text",
    [
        f"{N['rows'] / 1000:.0f} thousand",
        f"{100 * N['resigned']:.1f}%",
        f"has {100 * TEN['of_all']:.0f}% of all",
        f"{100 * TEN['resigned']:.0f}% resign, {TEN['times_average']:.1f} times",
        f"AUC of {N['auc_test']:.3f}",
        f"{N['auc_low']:.3f} to {N['auc_high']:.3f}",
        f"expect {NEW['auc']:.3f}",
        f"{100 * RATES['tenure', '0']:.1f}%",
        f"{100 * RATES['tenure', '180']:.1f}%",
        f"{100 * RATES['pay_band', 'under 60%']:.1f}%",
        f"{100 * RATES['pay_band', 'over 160%']:.1f}%",
        f"from {LOG.auc['2_trees']:.3f} to {PERSONAL['without_personal_but_age']:.3f}",
        f"R$ {N['example']['list']:.0f}",
        f"R$ {N['example']['random']:.0f}",
        f"{N['auc_test']:.4f}",
        *(f"{v:.4f}" for v in LOG.auc.iloc[1:]),
    ],
)
def test_readme_numbers_come_from_the_results(text):
    assert text in README


def test_kaggle_numbers_in_readme():
    k = json.loads((ROOT / "results/competition.json").read_text(encoding="utf-8"))
    for name, auc in k["auc_folds"].items():
        assert f"{auc:.5f}" in README, name
    assert f"**{k['public_score']:.4f}**" in README
    assert f"place {k['public_rank']:,} of {k['teams']:,} teams" in README
    assert k["notebook"] in README
