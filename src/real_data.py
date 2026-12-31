"""HELOC loader, preprocessing and splits.

Data: FICO HELOC, OpenML ID 45553 (FICO-HELOC-cleaned). Rows that are entirely
-9 are already removed and the special values -7/-8/-9 are already encoded as
missing. Target: RiskPerformance, with "Bad" = 1 (the outcome a denial is about).

Preprocessing is fitted on the TRAINING rows of each split only:
  - median imputation of missing values;
  - a 0/1 missing-indicator column only for features where more than 5% of the
    training rows are missing (the special values can carry signal, e.g. -7 =
    "never delinquent").
LIME, SHAP and the faithfulness measure then all see the same imputed matrix,
so no explainer ever creates an impossible value from a special code.

Splits: 5 stratified folds with DISJOINT test folds, so every applicant is a
test case in exactly one split. Split 1 is exploratory, splits 2-5 are
confirmatory. Inside each training part a validation share is held out for
calibrating the confidence baseline.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

TARGET = "RiskPerformance"
OPENML_ID = 45553


def load_heloc(path=None, data_id=OPENML_ID, cache_dir=None):
    """Return (X: DataFrame with the 23 features, y: 0/1 array, 1 = Bad).

    path: optional local CSV with the same columns (e.g. a downloaded copy).
    Otherwise the data is fetched from OpenML and cached by scikit-learn.
    """
    if path is not None:
        df = pd.read_csv(path)
    else:
        from sklearn.datasets import fetch_openml
        df = fetch_openml(data_id=data_id, as_frame=True, data_home=cache_dir).frame
    return split_target(df)


def split_target(df):
    """Separate the target and encode it as 1 = Bad, 0 = Good."""
    if TARGET not in df.columns:
        raise ValueError(f"expected a '{TARGET}' column")
    raw = df[TARGET].astype(str).str.strip().str.lower()
    if not set(raw.unique()) <= {"bad", "good"}:
        raise ValueError(f"unexpected target values: {sorted(raw.unique())}")
    y = (raw == "bad").astype(int).to_numpy()
    X = df.drop(columns=[TARGET]).apply(pd.to_numeric, errors="coerce")
    # Defensive: if a raw copy still holds the codes, treat them as missing.
    X = X.mask(X.isin([-7, -8, -9]))
    return X, y


@dataclass
class Preprocessor:
    """Median imputation + missing indicators, fitted on training rows only."""

    indicator_threshold: float = 0.05
    medians_: pd.Series = field(default=None, init=False)
    indicator_cols_: list = field(default_factory=list, init=False)
    feature_names_: list = field(default_factory=list, init=False)

    def fit(self, X: pd.DataFrame):
        self.medians_ = X.median()
        miss = X.isna().mean()
        self.indicator_cols_ = [c for c in X.columns if miss[c] > self.indicator_threshold]
        self.feature_names_ = list(X.columns) + [f"{c}_missing" for c in self.indicator_cols_]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        filled = X.fillna(self.medians_)
        flags = [X[c].isna().astype(float).to_numpy() for c in self.indicator_cols_]
        return np.column_stack([filled.to_numpy(dtype=float)] + flags) if flags else \
            filled.to_numpy(dtype=float)


@dataclass
class Split:
    number: int            # 1 = exploratory, 2-5 = confirmatory
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray      # for calibrating the confidence baseline
    y_val: np.ndarray
    X_test: np.ndarray     # applicants to explain (at most n_explain)
    y_test: np.ndarray
    test_index: np.ndarray  # row numbers in the original data, for traceability
    feature_names: list
    preprocessor: Preprocessor

    @property
    def exploratory(self):
        return self.number == 1


def make_splits(X: pd.DataFrame, y, n_splits=5, n_explain=500, val_share=0.15, seed=0):
    """Five splits with disjoint test folds; preprocessing fitted per split."""
    y = np.asarray(y)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    splits = []
    for number, (train_idx, test_idx) in enumerate(folds.split(X, y), start=1):
        tr_idx, val_idx = train_test_split(train_idx, test_size=val_share, stratify=y[train_idx],
                                           random_state=seed + number)
        prep = Preprocessor().fit(X.iloc[tr_idx])
        explain_idx = np.sort(rng.choice(test_idx, size=min(n_explain, len(test_idx)),
                                         replace=False))
        splits.append(Split(
            number=number,
            X_train=prep.transform(X.iloc[tr_idx]), y_train=y[tr_idx],
            X_val=prep.transform(X.iloc[val_idx]), y_val=y[val_idx],
            X_test=prep.transform(X.iloc[explain_idx]), y_test=y[explain_idx],
            test_index=explain_idx, feature_names=prep.feature_names_, preprocessor=prep,
        ))
    return splits
