"""Матрицы признаков, временно́е разбиение и предобработка для разных семейств моделей."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import CAT_FEATURES, CONTRACT_TYPES, OBJECT_TYPES, REGIONS

CATEGORIES = {"object_type": OBJECT_TYPES, "contract_type": CONTRACT_TYPES, "region": REGIONS}
SKEWED = ["budget_mln", "budget_per_month", "payment_delay_days", "weather_downtime_days",
          "change_orders", "supply_disruptions", "contractor_exp_years"]


def temporal_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Учимся на прошлом, проверяем на будущем: 2018–2022 / 2023 / 2024."""
    return {
        "train": df[df["end_year"] <= 2022].copy(),
        "valid": df[df["end_year"] == 2023].copy(),
        "test": df[df["end_year"] == 2024].copy(),
    }


def cv_folds(train: pd.DataFrame, first_val_year: int = 2019) -> list[tuple[np.ndarray, np.ndarray]]:
    """Кросс-валидация с расширяющимся окном внутри train: 2018→2019, 2018–19→2020, … (4 блока)."""
    years = sorted(train["end_year"].unique())
    folds = []
    for y in [y for y in years if y >= first_val_year]:
        tr = np.where(train["end_year"].to_numpy() < y)[0]
        va = np.where(train["end_year"].to_numpy() == y)[0]
        folds.append((tr, va))
    return folds


def to_catboost(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in CAT_FEATURES:
        if c in X:
            X[c] = X[c].astype(str)
    return X


def to_lightgbm(X: pd.DataFrame) -> pd.DataFrame:
    """Фиксированные категории: одинаковое кодирование при обучении и в приложении."""
    X = X.copy()
    for c in CAT_FEATURES:
        if c in X:
            X[c] = pd.Categorical(X[c].astype(str), categories=CATEGORIES[c])
    return X


def to_ordinal(X: pd.DataFrame) -> pd.DataFrame:
    """Коды категорий для случайного леса (пропуски лес обрабатывает сам)."""
    X = X.copy()
    for c in CAT_FEATURES:
        if c in X:
            X[c] = pd.Categorical(X[c].astype(str), categories=CATEGORIES[c]).codes.astype(float)
    return X


def linear_preprocessor(features: list[str]) -> ColumnTransformer:
    """Для линейной модели: one-hot, ln(1+x), медиана train + флаг пропуска, масштаб."""
    cats = [c for c in features if c in CAT_FEATURES]
    nums = [c for c in features if c not in CAT_FEATURES]
    skew = [c for c in nums if c in SKEWED]
    plain = [c for c in nums if c not in SKEWED]
    num_log = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler()),
    ])
    num_plain = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())])
    return ColumnTransformer([
        ("cat", OneHotEncoder(categories=[CATEGORIES[c] for c in cats], handle_unknown="ignore"), cats),
        ("log", num_log, skew),
        ("num", num_plain, plain),
    ])
