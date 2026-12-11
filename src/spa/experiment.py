"""Вычислительный эксперимент: конфигурации свойств данных × независимые реализации."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .causal import run_once
from .generator import STRENGTH_RU, GenConfig, true_effects

BASE = GenConfig(n=1000, strength="medium", n_latent=0, nonlinear=False, missing_share=0.0)


def design() -> list[tuple[str, str, GenConfig]]:
    """База — «идеальные» условия; дальше меняется ровно одно свойство данных (+ реалистичный случай)."""
    cfgs = [("Объём выборки", "1000 (база)", BASE)]
    cfgs += [("Объём выборки", str(n), replace(BASE, n=n)) for n in (500, 5000, 10000)]
    cfgs += [("Сила связей", STRENGTH_RU[s], replace(BASE, strength=s)) for s in ("weak", "strong")]
    cfgs += [("Ненаблюдаемые причины", str(k), replace(BASE, n_latent=k)) for k in (1, 2)]
    cfgs += [("Зависимости", "нелинейные", replace(BASE, nonlinear=True))]
    cfgs += [("Пропуски", f"{int(m * 100)} %", replace(BASE, missing_share=m)) for m in (0.1, 0.2)]
    cfgs += [("Реалистичный случай", "2 скрытые, нелин., 10 % пропусков",
              replace(BASE, n_latent=2, nonlinear=True, missing_share=0.1))]
    return cfgs


def te_key(cfg: GenConfig) -> tuple:
    return (cfg.strength, cfg.n_latent, cfg.nonlinear)


def all_true_effects(cfgs, n_sim: int = 200_000) -> dict:
    out = {}
    for _, _, cfg in cfgs:
        k = te_key(cfg)
        if k not in out:
            out[k] = true_effects(cfg, n_sim=n_sim)
    return out


def one_job(cfg_id: int, group: str, level: str, cfg: GenConfig, rep: int, te: pd.Series) -> tuple[dict, pd.DataFrame]:
    r = run_once(cfg, seed=rep, te=te)
    row = {"config_id": cfg_id, "group": group, "level": level, "rep": rep, **cfg.as_dict(), **r["metrics"]}
    est = r["table"].drop(columns=["adjustment"]).reset_index().assign(config_id=cfg_id, rep=rep)
    return row, est


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    cols = ["naive_rel_err", "dowhy_rel_err", "dml_rel_err", "perm_spearman", "shap_spearman", "dowhy_spearman",
            "perm_agree_rank", "shap_agree_rank", "pc_shd", "pc_missing_edges", "pc_extra_edges"]
    agg = []
    for (cid, g, lvl), d in runs.groupby(["config_id", "group", "level"], sort=True):
        row = {"config_id": cid, "group": g, "level": lvl, "reps": len(d)}
        for c in cols:
            v = d[c].to_numpy(float)
            row[f"{c}_mean"] = float(np.mean(v))
            half = 1.96 * np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            row[f"{c}_lo"], row[f"{c}_hi"] = float(np.mean(v) - half), float(np.mean(v) + half)
        row["perm_agree_top3_share"] = float((d["perm_agree_rank"] <= 3).mean())
        row["shap_agree_top3_share"] = float((d["shap_agree_rank"] <= 3).mean())
        agg.append(row)
    return pd.DataFrame(agg)
