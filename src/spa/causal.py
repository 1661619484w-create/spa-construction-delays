"""Сопоставление истинных причинных эффектов с причинными оценками и показателями важности.

Методы на одной выборке:
  naive     — парная регрессия Y на X (то, что даёт «корреляционный» взгляд);
  dowhy     — DoWhy: идентификация по графу (backdoor) + линейная регрессия;
  dml       — EconML LinearDML: тот же набор поправок, но гибкие модели LightGBM для Y и X;
  perm/shap — перестановочная важность и средний |SHAP| модели CatBoost на всех доступных признаках.
Плюс восстановление структуры алгоритмом PC (causal-learn) и SHD до истинного графа.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from dowhy import CausalModel
from dowhy.causal_estimators.linear_regression_estimator import LinearRegressionEstimator
from econml.dml import LinearDML
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from .config import FACTORS
from .dag import OBSERVED_EDGES, observed_graph
from .generator import GenConfig, generate, true_effects

warnings.filterwarnings("ignore")

Y = "delay_days"
IMPORTANCE_FEATURES = ["object_type", "region", "contract_type", "budget_mln", "planned_duration_days",
                       "winter_end", "contractor_exp_years", "payment_delay_days", "change_orders",
                       "supply_disruptions", "weather_downtime_days", "ext_agreements"]
FEATURE_TO_FACTOR = {"contract_type": "is_gov"}
PC_VARS = ["is_gov", "budget_mln", "planned_duration_days", "winter_end", "contractor_exp_years",
           "payment_delay_days", "change_orders", "supply_disruptions", "weather_downtime_days", Y,
           "ext_agreements"]
METHODS = {"naive": "Парная регрессия", "dowhy": "DoWhy (backdoor + регрессия)", "dml": "EconML DML",
           "perm": "Перестановочная важность", "shap": "SHAP (|вклад|)"}

_ESTIMANDS: dict[str, object] = {}


def _impute(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind in "fi" and d[c].isna().any():
            d[c] = d[c].fillna(d[c].median())
    return d


def _estimand(treatment: str, data: pd.DataFrame):
    """Идентификация по графу выполняется один раз на фактор (граф не меняется)."""
    if treatment not in _ESTIMANDS:
        cm = CausalModel(data=data, treatment=treatment, outcome=Y, graph=observed_graph())
        _ESTIMANDS[treatment] = cm.identify_effect(proceed_when_unidentifiable=True)
    return _ESTIMANDS[treatment]


def _design(data: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if not cols:
        return None
    return pd.get_dummies(data[cols], columns=[c for c in cols if data[c].dtype.kind not in "fiub"],
                          drop_first=True, dtype=float).to_numpy(dtype=float)


def estimate_effects(obs: pd.DataFrame, use_dml: bool = True, seed: int = 0) -> pd.DataFrame:
    data = _impute(obs.drop(columns=[c for c in ["planned_end", "contract_type"] if c in obs]))
    rows = []
    for f, meta in FACTORS.items():
        dose = 1.0 if meta["binary"] else float(meta["shift"])
        x, y = data[f].to_numpy(float), data[Y].to_numpy(float)
        naive = float(np.polyfit(x, y, 1)[0] * dose) if x.std() > 0 else np.nan
        ie = _estimand(f, data)
        if getattr(ie, "no_directed_path", False):
            dw, dm, adj = 0.0, 0.0, []
        else:
            adj = list(ie.get_backdoor_variables())
            est = LinearRegressionEstimator(identified_estimand=ie)
            est.fit(data)
            dw = float(est.estimate_effect(data, control_value=0, treatment_value=dose).value)
            dm = np.nan
            if use_dml:
                W = _design(data, adj)
                mt = (LGBMClassifier(n_estimators=150, num_leaves=15, verbose=-1, n_jobs=1, random_state=seed)
                      if meta["binary"] else
                      LGBMRegressor(n_estimators=150, num_leaves=15, verbose=-1, n_jobs=1, random_state=seed))
                dml = LinearDML(model_y=LGBMRegressor(n_estimators=150, num_leaves=15, verbose=-1, n_jobs=1,
                                                      random_state=seed),
                                model_t=mt, discrete_treatment=meta["binary"], cv=3, random_state=seed)
                dml.fit(y, x.astype(int) if meta["binary"] else x, X=None, W=W)
                dm = float(dml.ate()) * dose
        rows.append({"factor": f, "naive": naive, "dowhy": dw, "dml": dm, "adjustment": ", ".join(adj)})
    return pd.DataFrame(rows).set_index("factor")


def importance(obs: pd.DataFrame, seed: int = 0, max_rows: int = 3000) -> pd.DataFrame:
    """Важность признаков прогнозной модели — то, чем обычно «объясняют» модели."""
    d = obs.sample(n=min(len(obs), max_rows), random_state=seed) if len(obs) > max_rows else obs
    X = d[IMPORTANCE_FEATURES].copy()
    for c in ["object_type", "region", "contract_type"]:
        X[c] = X[c].astype(str)
    y = d[Y].to_numpy(float)
    m = CatBoostRegressor(iterations=300, depth=6, learning_rate=0.08, loss_function="MAE", random_seed=seed,
                          verbose=0, allow_writing_files=False, thread_count=1)
    m.fit(X, y, cat_features=[0, 1, 2])
    perm = permutation_importance(m, X, y, scoring="neg_mean_absolute_error", n_repeats=5, random_state=seed)
    shap = np.abs(m.get_feature_importance(type="ShapValues", data=Pool(X, cat_features=[0, 1, 2]))[:, :-1]).mean(0)
    imp = pd.DataFrame({"perm": perm.importances_mean, "shap": shap}, index=IMPORTANCE_FEATURES)
    imp.index = [FEATURE_TO_FACTOR.get(i, i) for i in imp.index]
    return imp.loc[[f for f in FACTORS]]


def factor_sd(obs: pd.DataFrame) -> pd.Series:
    d = _impute(obs)
    return pd.Series({f: float(d[f].std()) for f in FACTORS})


def structure_shd(obs: pd.DataFrame, alpha: float = 0.01) -> dict:
    """PC (критерий Фишера) после учёта корневых категориальных признаков; SHD до истинного CPDAG."""
    from causallearn.graph.Dag import Dag
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.graph.SHD import SHD
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.DAG2CPDAG import dag2cpdag

    d = _impute(obs)
    Z = pd.get_dummies(d[["object_type", "region"]], drop_first=True, dtype=float).to_numpy()
    Z = np.column_stack([np.ones(len(d)), Z])
    M = d[PC_VARS].astype(float).to_numpy()
    M[:, PC_VARS.index("budget_mln")] = np.log(M[:, PC_VARS.index("budget_mln")])
    R = M - Z @ np.linalg.lstsq(Z, M, rcond=None)[0]  # остатки после учёта типа объекта и региона
    names = [f"X{i + 1}" for i in range(len(PC_VARS))]
    cg = pc(R, alpha, "fisherz", show_progress=False, node_names=names)
    nodes = [GraphNode(n) for n in names]
    dag = Dag(nodes)
    idx = {v: i for i, v in enumerate(PC_VARS)}
    true_edges = [(a, b) for a, b in OBSERVED_EDGES if a in idx and b in idx]
    for a, b in true_edges:
        dag.add_directed_edge(nodes[idx[a]], nodes[idx[b]])
    truth = dag2cpdag(dag)
    est_adj = {frozenset((i, j)) for i in range(len(names)) for j in range(len(names))
               if i < j and cg.G.graph[i, j] != 0}
    true_adj = {frozenset((idx[a], idx[b])) for a, b in true_edges}
    return {"shd": int(SHD(truth, cg.G).get_shd()), "true_edges": len(true_adj),
            "found_edges": len(est_adj), "missing_edges": len(true_adj - est_adj),
            "extra_edges": len(est_adj - true_adj)}


def run_once(cfg: GenConfig, seed: int, te: pd.Series | None = None, use_dml: bool = True,
             with_structure: bool = True) -> dict:
    """Одна реализация: генерация → оценки → важность → (структура). Истинные эффекты можно передать."""
    obs, _ = generate(cfg, seed)
    te = true_effects(cfg) if te is None else te
    est = estimate_effects(obs, use_dml=use_dml, seed=seed)
    imp = importance(obs, seed=seed)
    sd = factor_sd(obs)
    table = est.join(imp)
    table["true"] = te
    table["sd"] = sd
    out = {"table": table}
    # согласованность рангов: истинный вклад = |эффект на единицу| × СКО фактора
    per_unit = {f: table.loc[f, "true"] / (1.0 if FACTORS[f]["binary"] else FACTORS[f]["shift"]) for f in FACTORS}
    true_contrib = pd.Series({f: abs(per_unit[f]) * table.loc[f, "sd"] for f in FACTORS})
    metrics = {}
    for m in ["naive", "dowhy", "dml"]:
        e = table[m]
        nz = table["true"].abs() > 1e-9
        metrics[f"{m}_rel_err"] = float((np.abs(e[nz] - table["true"][nz]) / table["true"][nz].abs()).mean())
        metrics[f"{m}_sign_ok"] = float((np.sign(e[nz]) == np.sign(table["true"][nz])).mean())
        metrics[f"{m}_agree_abs"] = float(abs(e["ext_agreements"])) if not np.isnan(e["ext_agreements"]) else np.nan
    for m in ["perm", "shap"]:
        metrics[f"{m}_spearman"] = float(spearmanr(table[m], true_contrib).statistic)
        metrics[f"{m}_agree_rank"] = int(table[m].rank(ascending=False)["ext_agreements"])
    metrics["dowhy_spearman"] = float(spearmanr((table["dowhy"] / [1.0 if FACTORS[f]["binary"] else FACTORS[f]["shift"]
                                                                    for f in FACTORS]).abs() * table["sd"],
                                                true_contrib).statistic)
    if with_structure:
        metrics.update({f"pc_{k}": v for k, v in structure_shd(obs).items()})
    out["metrics"] = metrics
    return out
