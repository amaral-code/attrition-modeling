"""Nothing that is only known after 31 January may enter the table."""

import json

import numpy as np
import pandas as pd
import pytest

from extract.kaggle import credentials
from extract.prepare import prepare, tenure

ROW = {
    "pay": 5000.0,
    "left_month": 0,
    "reason": "0",
    "months": 30.0,
    "age": 30,
    "schooling": 9,
    "hours": 40,
    "sex": "1",
    "race": "2",
    "occupation": "212405",
    "city": "355030",
    "industry": "6201501",
    "legal_nature": "2062",
    "small_company_tax": "0",
    "disability": "0",
    "nationality": "10",
    "contract": "10",
}


def test_only_resignations_count():
    d = prepare(pd.DataFrame([ROW, ROW | {"left_month": 6, "reason": "21"}, ROW | {"left_month": 6, "reason": "11"}]))
    assert d.resigned.tolist() == [0, 1, 0]


def test_who_left_in_january_or_was_not_paid_is_out():
    assert len(prepare(pd.DataFrame([ROW | {"left_month": 1, "reason": "21"}, ROW | {"pay": 0.0}, ROW]))) == 1


def test_columns_that_tell_the_future_are_out():
    d = prepare(pd.DataFrame([ROW]))
    assert not {"left_month", "reason", "months"} & set(d) and d.state.iloc[0] == "35"


def test_tenure_is_the_same_for_who_stayed_and_who_left():
    """Both joined 30 months before 1 January: one stayed all year (42 months), the other left in the middle of June (35.5)."""
    assert tenure(pd.Series([42.0, 35.5]), pd.Series([0, 6])).tolist() == [24, 24]
    assert np.isfinite(tenure(pd.Series([1.0]), pd.Series([0])).astype(float)).all()


def test_missing_token_explains_what_to_do(tmp_path):
    with pytest.raises(SystemExit, match="Create one"):
        credentials(tmp_path)
    (tmp_path / ".kaggle").mkdir()
    (tmp_path / ".kaggle" / "kaggle.json").write_text(json.dumps({"username": "u", "key": "k"}))
    assert credentials(tmp_path) == ("u", "k")
