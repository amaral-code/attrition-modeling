"""Reads any folder in the format of a competition (train.csv, test.csv, sample_submission.csv) and finds out the columns."""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

TEXT = {"occupation": str, "city": str, "industry": str, "legal_nature": str, "nationality": str, "contract": str, "state": str, "sex": str, "race": str, "small_company_tax": str, "disability": str}


@dataclass
class Data:
    train: pd.DataFrame
    test: pd.DataFrame
    target: str
    key: str
    categorical: list[str]
    numeric: list[str]
    folder: Path = field(default=Path())

    @property
    def y(self) -> pd.Series:
        return self.train[self.target]


class FormatError(Exception):
    """The folder is not in the format of a competition."""


def load(folder: Path) -> Data:
    train, test, sample = (pd.read_csv(folder / f"{n}.csv", dtype=TEXT) for n in ("train", "test", "sample_submission"))
    key, target = sample.columns[:2]
    if target not in train or target in test:
        raise FormatError(f"target {target!r} must be in train.csv only")
    if not sample[key].equals(test[key]):
        raise FormatError("sample_submission.csv and test.csv have different ids")
    if not pd.api.types.is_numeric_dtype(train[target]):  # Yes/No
        train[target] = (train[target] == sorted(train[target].unique())[-1]).astype(int)
    if set(train[target].unique()) != {0, 1}:
        raise FormatError("only problems with two classes")
    if set(train[key]) & set(test[key]):
        raise FormatError("the same id is in train and test")
    columns = [c for c in test if c != key]
    categorical = [c for c in columns if not pd.api.types.is_numeric_dtype(train[c])]
    return Data(train, test, target, key, categorical, [c for c in columns if c not in categorical], folder)
