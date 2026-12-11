"""Модели прогноза задержки: обёртка, подбор Optuna на временно́й кросс-валидации, оценка."""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline

from .config import CAT_FEATURES, SEED
from .features import linear_preprocessor, to_catboost, to_lightgbm, to_ordinal

MODEL_NAMES = {"median": "Медиана (база)", "huber": "Линейная (Хьюбер)", "rf": "Случайный лес",
               "lgbm": "LightGBM", "catboost": "CatBoost"}


class DelayModel:
    """Единый интерфейс: fit/predict на исходном DataFrame, внутри — нужная предобработка."""

    def __init__(self, kind: str, features: list[str], params: dict | None = None):
        self.kind, self.features, self.params = kind, list(features), dict(params or {})
        self.model = None
        self.best_iteration_ = None

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features]
        if self.kind == "catboost":
            return to_catboost(X)
        if self.kind == "lgbm":
            return to_lightgbm(X)
        if self.kind == "rf":
            return to_ordinal(X)
        return X

    def fit(self, df: pd.DataFrame, y, eval_df: pd.DataFrame | None = None, eval_y=None):
        X = self._X(df)
        p = dict(self.params)
        if self.kind == "median":
            self.model = DummyRegressor(strategy="median").fit(X, y)
        elif self.kind == "huber":
            self.model = Pipeline([("prep", linear_preprocessor(self.features)),
                                   ("reg", HuberRegressor(max_iter=2000, **p))]).fit(X, y)
        elif self.kind == "rf":
            self.model = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, **p).fit(X, y)
        elif self.kind == "lgbm":
            n_est = p.pop("n_estimators", 2000)
            self.model = lgb.LGBMRegressor(objective="l1", n_estimators=n_est, random_state=SEED,
                                           subsample_freq=1, verbose=-1, n_jobs=2, **p)
            if eval_df is not None:
                self.model.fit(X, y, eval_set=[(self._X(eval_df), eval_y)], eval_metric="l1",
                               callbacks=[lgb.early_stopping(50, verbose=False)])
                self.best_iteration_ = int(self.model.best_iteration_ or n_est)
            else:
                self.model.fit(X, y)
        elif self.kind == "catboost":
            n_it = p.pop("iterations", 2000)
            self.model = CatBoostRegressor(loss_function="MAE", iterations=n_it, random_seed=SEED, verbose=0,
                                           allow_writing_files=False, thread_count=2, **p)
            cats = [c for c in self.features if c in CAT_FEATURES]
            if eval_df is not None:
                self.model.fit(X, y, cat_features=cats, eval_set=(self._X(eval_df), eval_y),
                               early_stopping_rounds=50, use_best_model=True)
                self.best_iteration_ = int(self.model.get_best_iteration() + 1)
            else:
                self.model.fit(X, y, cat_features=cats)
        else:
            raise ValueError(self.kind)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(self._X(df)), dtype=float)


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def bootstrap_ci(y, p, n_boot: int = 2000, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    err = np.abs(np.asarray(y, float) - np.asarray(p, float))
    idx = rng.integers(0, len(err), (n_boot, len(err)))
    m = err[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_bootstrap_diff(y, p_a, p_b, n_boot: int = 2000, seed: int = SEED) -> dict:
    """MAE(a) − MAE(b) и 95 % ДИ парным бутстрепом (одни и те же проекты)."""
    rng = np.random.default_rng(seed)
    d = np.abs(np.asarray(y) - np.asarray(p_a)) - np.abs(np.asarray(y) - np.asarray(p_b))
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5))}


def _inner_split(df: pd.DataFrame, frac: float = 0.15):
    """Последние 15 % обучающей части (по дате сдачи) — для ранней остановки бустинга."""
    order = np.argsort(df["planned_end"].to_numpy(), kind="stable")
    cut = int(len(df) * (1 - frac))
    return df.iloc[order[:cut]], df.iloc[order[cut:]]


def cv_score(kind: str, params: dict, train: pd.DataFrame, folds, features, target="delay_days") -> dict:
    preds = np.full(len(train), np.nan)
    iters = []
    for tr_idx, va_idx in folds:
        tr, va = train.iloc[tr_idx], train.iloc[va_idx]
        m = DelayModel(kind, features, params)
        if kind in ("lgbm", "catboost"):
            fit_part, stop_part = _inner_split(tr)
            m.fit(fit_part, fit_part[target], stop_part, stop_part[target])
            iters.append(m.best_iteration_)
        else:
            m.fit(tr, tr[target])
        preds[va_idx] = m.predict(va)
    mask = ~np.isnan(preds)
    return {"cv_mae": mae(train[target].to_numpy()[mask], preds[mask]), "oof": preds,
            "iters": int(np.median(iters)) if iters else None}


SEARCH_SPACES = {
    "huber": lambda t: {"epsilon": t.suggest_float("epsilon", 1.1, 3.0),
                        "alpha": t.suggest_float("alpha", 1e-4, 1.0, log=True)},
    "rf": lambda t: {"max_depth": t.suggest_int("max_depth", 4, 20),
                     "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 20),
                     "max_features": t.suggest_float("max_features", 0.2, 1.0)},
    "lgbm": lambda t: {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                       "num_leaves": t.suggest_int("num_leaves", 8, 64),
                       "min_child_samples": t.suggest_int("min_child_samples", 5, 50),
                       "subsample": t.suggest_float("subsample", 0.6, 1.0),
                       "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
                       "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10.0, log=True)},
    "catboost": lambda t: {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                           "depth": t.suggest_int("depth", 3, 8),
                           "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True)},
}


def tune(kind: str, train, folds, features, n_trials: int, log_rows: list, data_hash: str) -> dict:
    """Байесовский подбор (TPE) с фиксированным seed; каждая попытка пишется в журнал."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    iters_by_trial = {}

    def objective(trial):
        params = SEARCH_SPACES[kind](trial)
        res = cv_score(kind, params, train, folds, features)
        iters_by_trial[trial.number] = res["iters"]
        log_rows.append({"model": kind, "stage": "optuna", "trial": trial.number, "params": json.dumps(params),
                         "cv_mae": round(res["cv_mae"], 3), "iterations": res["iters"],
                         "data_sha256": data_hash[:12], "seed": SEED})
        return res["cv_mae"]

    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    it = iters_by_trial[study.best_trial.number]
    if kind == "catboost":
        best["iterations"] = int(it / 0.85)  # дообучение на всех строках: чуть больше деревьев
    if kind == "lgbm":
        best["n_estimators"] = int(it / 0.85)
    return {"params": best, "cv_mae": study.best_value, "trials": len(study.trials),
            "history": [t.value for t in study.trials]}


def conformal_q(y_cal, lo_cal, hi_cal, alpha: float = 0.2) -> float:
    """Поправка конформной квантильной регрессии (CQR) по калибровочному году."""
    s = np.maximum(np.asarray(lo_cal) - y_cal, y_cal - np.asarray(hi_cal))
    n = len(s)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def fit_quantile(df, y, features, params, alpha) -> lgb.LGBMRegressor:
    p = {k: v for k, v in params.items() if k != "n_estimators"}
    m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=params.get("n_estimators", 500),
                          random_state=SEED, subsample_freq=1, verbose=-1, n_jobs=2, **p)
    return m.fit(to_lightgbm(df[features]), y)


def fit_classifier(df, y, features, params) -> lgb.LGBMClassifier:
    p = {k: v for k, v in params.items() if k != "n_estimators"}
    m = lgb.LGBMClassifier(objective="binary", n_estimators=params.get("n_estimators", 500),
                           random_state=SEED, subsample_freq=1, verbose=-1, n_jobs=2, **p)
    return m.fit(to_lightgbm(df[features]), y)


def best_threshold(y_true, proba, cost_fn: float = 5.0, cost_fp: float = 1.0) -> tuple[float, pd.DataFrame]:
    """Порог флага по цене ошибок: пропуск срыва в 5 раз дороже лишней проверки."""
    rows = []
    for t in np.round(np.arange(0.01, 0.96, 0.01), 2):
        flag = proba >= t
        fn = int(((y_true == 1) & ~flag).sum())
        fp = int(((y_true == 0) & flag).sum())
        rows.append({"threshold": t, "cost": cost_fn * fn + cost_fp * fp, "fn": fn, "fp": fp})
    table = pd.DataFrame(rows)
    best = table[table["cost"] == table["cost"].min()]["threshold"].max()  # при равной цене — меньше тревог
    return float(best), table


def catboost_classifier(df, y, features, params) -> CatBoostClassifier:
    p = {k: v for k, v in params.items() if k not in ("iterations",)}
    m = CatBoostClassifier(loss_function="Logloss", iterations=params.get("iterations", 500), random_seed=SEED,
                           verbose=0, allow_writing_files=False, thread_count=2, **p)
    return m.fit(to_catboost(df[features]), y, cat_features=[c for c in features if c in CAT_FEATURES])
