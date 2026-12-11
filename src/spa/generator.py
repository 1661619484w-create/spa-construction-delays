"""Генератор данных о строительных проектах с заданной причинной структурой (SCM).

Каждая переменная вычисляется из своих причин и собственного случайного шума. Все шумы
выбираются заранее (draw_noise), поэтому одну и ту же выборку можно «прогнать» при
вмешательстве do(X := ...) с теми же шумами и получить ИСТИННЫЙ причинный эффект.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .config import FACTORS, OBJECT_TYPE_P, OBJECT_TYPES, REGION_P, REGIONS

STRENGTH = {"weak": 0.5, "medium": 1.0, "strong": 1.5}
STRENGTH_RU = {"weak": "слабая", "medium": "средняя", "strong": "сильная"}

# параметры механизмов
_P_GOV = {"Жилые дома": 0.20, "Коммерческие": 0.05, "Дороги и мосты": 0.95, "Социальные": 0.90, "Промышленные": 0.30}
_BUDGET_MED = {"Жилые дома": 600, "Коммерческие": 350, "Дороги и мосты": 250, "Социальные": 300, "Промышленные": 900}
_DUR_BASE = {"Жилые дома": 540, "Коммерческие": 420, "Дороги и мосты": 300, "Социальные": 450, "Промышленные": 600}
_CHANGES_EFF = {"Жилые дома": 0.0, "Коммерческие": -0.1, "Дороги и мосты": -0.2, "Социальные": 0.2, "Промышленные": 0.35}
_DISR_EFF = {"Жилые дома": 0.0, "Коммерческие": 0.0, "Дороги и мосты": 0.1, "Социальные": 0.0, "Промышленные": 0.3}
_PRICE = {"Центр": 1.3, "Северо-Запад": 1.15, "Юг": 0.9, "Поволжье": 0.85, "Урал": 0.95, "Сибирь и ДВ": 1.05}
_CLIMATE = {"Центр": 1.0, "Северо-Запад": 1.1, "Юг": 0.6, "Поволжье": 1.0, "Урал": 1.4, "Сибирь и ДВ": 1.7}

START_DATE = pd.Timestamp("2018-01-01")
END_DATE = pd.Timestamp("2024-12-31")
INTERCEPT = -44.0  # подобран так, чтобы доля опоздавших проектов была около 71 % (см. tests)
# коэффициенты механизма задержки (дни) при средней силе связей; сила weak/strong умножает их на 0.5/1.5
C = {
    "pay_lin": 0.8, "pay_jump": 1.1, "pay_tail": 0.45,
    "changes": 11.0, "disr": 3.0, "weather": 1.6, "weather_scale": 6.5,
    "winter": 18.0, "dur": 0.05, "gov": 5.0, "exp_lin": 1.5, "exp_log2": 12.0,
    "latent": 12.0, "noise": 20.0,
}

PROCESS_FACTORS = ["payment_delay_days", "change_orders", "supply_disruptions", "weather_downtime_days"]


@dataclass(frozen=True)
class GenConfig:
    n: int = 1000
    strength: str = "medium"  # weak / medium / strong
    n_latent: int = 2  # 0, 1, 2 ненаблюдаемых общих причин
    nonlinear: bool = True  # пороги, взаимодействия и редкие «долгострои»
    missing_share: float = 0.0  # доля пропусков (MCAR) в факторах хода работ и опыте подрядчика
    noise_share: float = 0.0  # шум измерения наблюдаемых факторов, доля от значения

    def as_dict(self) -> dict:
        return asdict(self)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def draw_noise(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Все экзогенные шумы модели. Порядок фиксирован → воспроизводимость по seed."""
    keys_u = ["type", "region", "gov", "end", "dec", "newfirm", "newfirm_val", "pay_any", "pay_amt",
              "changes", "disr", "weather", "ld", "ld_size", "agree"]
    keys_z = ["budget", "dur", "exp", "client", "contr", "delay"]
    noise = {f"u_{k}": rng.random(n) for k in keys_u}
    noise.update({f"z_{k}": rng.standard_normal(n) for k in keys_z})
    return noise


def _do(name: str, natural: np.ndarray, do: dict | None) -> np.ndarray:
    if do and name in do:
        v = do[name]
        out = v(natural) if callable(v) else np.full(natural.shape, v, dtype=float)
        return np.asarray(out, dtype=float)
    return natural


def simulate(noise: dict[str, np.ndarray], cfg: GenConfig, do: dict | None = None) -> pd.DataFrame:
    """Структурные уравнения. do = {переменная: значение или функция от естественного значения}."""
    n = len(noise["u_type"])
    m = STRENGTH[cfg.strength]
    l1 = 1.0 if cfg.n_latent >= 1 else 0.0  # U_client
    l2 = 1.0 if cfg.n_latent >= 2 else 0.0  # U_contractor
    u_client = noise["z_client"] * l1
    u_contr = noise["z_contr"] * l2

    obj = np.array(OBJECT_TYPES)[np.searchsorted(np.cumsum(OBJECT_TYPE_P), noise["u_type"] * 0.999999)]
    reg = np.array(REGIONS)[np.searchsorted(np.cumsum(REGION_P), noise["u_region"] * 0.999999)]
    p_gov = np.vectorize(_P_GOV.get)(obj)
    is_gov = _do("is_gov", (noise["u_gov"] < p_gov).astype(float), do)

    med = np.vectorize(_BUDGET_MED.get)(obj)
    price = np.vectorize(_PRICE.get)(reg)
    budget = np.clip(med * price * np.exp(0.8 * noise["z_budget"]), 10, 20000).round(1)
    budget = _do("budget_mln", budget, do)

    dur = np.vectorize(_DUR_BASE.get)(obj) * (budget / med) ** 0.25 * np.exp(0.2 * noise["z_dur"])
    dur = np.clip(dur, 90, 1460).round()
    dur = _do("planned_duration_days", dur, do)

    # плановая сдача: равномерно 2018–2024; у части госконтрактов — декабрь (конец бюджетного года)
    total = (END_DATE - START_DATE).days
    end_uniform = START_DATE + pd.to_timedelta(np.floor(noise["u_end"] * total), unit="D")
    yr = 2018 + np.floor(noise["u_end"] * 7).astype(int)
    day = (np.floor((noise["u_end"] * 7 - np.floor(noise["u_end"] * 7)) * 31) + 1).astype(int)
    end_dec = pd.to_datetime({"year": yr, "month": 12, "day": day})
    dec_mask = (is_gov > 0.5) & (noise["u_dec"] < 0.30)
    planned_end = pd.DatetimeIndex(np.where(dec_mask, end_dec.values, end_uniform.values))
    winter = np.isin(planned_end.month, [12, 1, 2]).astype(float)
    winter = _do("winter_end", winter, do)

    exp_years = 8.0 * np.exp(0.6 * noise["z_exp"] - 0.35 * u_contr)
    exp_years = np.clip(exp_years, 1.0, 40.0)
    new = noise["u_newfirm"] < 0.04
    exp_years = np.where(new, noise["u_newfirm_val"] * 0.9, exp_years).round(1)
    exp_years = _do("contractor_exp_years", exp_years, do)

    p_any = _sigmoid(-0.3 + 0.9 * is_gov + 0.6 * u_client + 0.15 * np.log(budget / 300))
    mean_amt = 28.0 * np.exp(0.35 * is_gov + 0.45 * u_client)
    amt = stats.gamma.ppf(noise["u_pay_amt"], a=1.3, scale=mean_amt / 1.3)
    pay = np.clip(np.where(noise["u_pay_any"] < p_any, amt, 0.0).round(), 0, 365)
    pay = np.clip(_do("payment_delay_days", pay, do), 0, None)

    lam_c = np.exp(0.55 + np.vectorize(_CHANGES_EFF.get)(obj) + 0.25 * is_gov
                   + 0.12 * np.log(budget / 300) + 0.35 * u_client)
    changes = np.clip(stats.poisson.ppf(noise["u_changes"], lam_c), 0, 30)
    changes = np.clip(_do("change_orders", changes, do), 0, None)

    lam_s = np.exp(0.1 + np.vectorize(_DISR_EFF.get)(obj) + 0.006 * np.minimum(pay, 120)
                   - 0.03 * (exp_years - 8) + 0.35 * u_contr)
    disr = np.clip(stats.poisson.ppf(noise["u_disr"], lam_s), 0, 30)
    disr = np.clip(_do("supply_disruptions", disr, do), 0, None)

    climate = np.vectorize(_CLIMATE.get)(reg)
    weather = (stats.gamma.ppf(noise["u_weather"], a=2.0, scale=C["weather_scale"]) * climate
               * (dur / 365) ** 0.7 * (1 + 0.7 * winter))
    weather = np.clip(_do("weather_downtime_days", weather.round(), do), 0, None)

    common = (C["weather"] * weather + C["winter"] * winter + C["dur"] * (dur - 450) + C["gov"] * is_gov)
    if cfg.nonlinear:
        # порог по неоплате (~45–90 дн), взаимодействия «изменения × долг» и «перебои × зима»
        g_pay = 0.25 * np.minimum(pay, 45) + C["pay_jump"] * np.clip(pay - 45, 0, 45) + C["pay_tail"] * np.maximum(pay - 90, 0)
        effect = (g_pay
                  + C["changes"] * changes * (0.5 + 1.5 * (pay > 30))
                  + C["disr"] * disr * (0.4 + 2.0 * winter)
                  - C["exp_log2"] * np.log2((exp_years + 1) / 9)
                  + common)
        p_ld = _sigmoid(-5.0 + 0.02 * m * pay + 0.5 * (obj == "Промышленные"))
        long_delay = (noise["u_ld"] < p_ld) * (300 + 600 * noise["u_ld_size"])
    else:
        effect = (C["pay_lin"] * pay + C["changes"] * changes + C["disr"] * disr
                  - C["exp_lin"] * (exp_years - 8) + common)
        long_delay = 0.0
    delay = (INTERCEPT + m * effect + C["latent"] * (u_client + u_contr)
             + C["noise"] * noise["z_delay"] + long_delay)
    delay = delay.round()

    pos = np.maximum(delay, 0)
    # допсоглашения о переносе срока — СЛЕДСТВИЕ задержки (на задержку не влияют)
    lam_a = is_gov * (0.1 + pos / 30) + (1 - is_gov) * (0.05 + pos / 60)
    agree = stats.poisson.ppf(noise["u_agree"], lam_a)
    agree = _do("ext_agreements", agree, do)

    return pd.DataFrame({
        "object_type": obj,
        "region": reg,
        "is_gov": is_gov.astype(int),
        "contract_type": np.where(is_gov > 0.5, "гос", "частный"),
        "budget_mln": budget,
        "planned_duration_days": dur.astype(int),
        "planned_end": planned_end,
        "winter_end": winter.astype(int),
        "contractor_exp_years": exp_years,
        "payment_delay_days": pay,
        "change_orders": changes,
        "supply_disruptions": disr,
        "weather_downtime_days": weather,
        "delay_days": delay,
        "ext_agreements": agree,
        "U_client": noise["z_client"],
        "U_contractor": noise["z_contr"],
    })


def observe(full: pd.DataFrame, cfg: GenConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Что видит аналитик: без латентных переменных, с шумом измерения и пропусками."""
    df = full.drop(columns=["U_client", "U_contractor"]).copy()
    cols = PROCESS_FACTORS + ["contractor_exp_years"]
    if cfg.noise_share > 0:
        for c in cols:
            noisy = df[c] * (1 + cfg.noise_share * rng.standard_normal(len(df)))
            df[c] = np.clip(noisy, 0, None).round(1 if c == "contractor_exp_years" else 0)
    if cfg.missing_share > 0:
        for c in cols:
            df.loc[rng.random(len(df)) < cfg.missing_share, c] = np.nan
    return df


def generate(cfg: GenConfig, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает (наблюдаемые данные, полные данные с латентными переменными)."""
    rng = np.random.default_rng(seed)
    noise = draw_noise(cfg.n, rng)
    full = simulate(noise, cfg)
    return observe(full, cfg, rng), full


def true_effects(cfg: GenConfig, seed: int = 2026, n_sim: int = 200_000) -> pd.Series:
    """Истинный средний причинный эффект каждого фактора на задержку (дни).

    Сдвиговые факторы: E[Y | do(X := X + shift)] − E[Y]; бинарные: E[Y | do(X=1)] − E[Y | do(X=0)].
    Считается прямым вмешательством в генератор при тех же шумах (common random numbers).
    """
    noise = draw_noise(n_sim, np.random.default_rng(seed))
    base = simulate(noise, cfg)["delay_days"].to_numpy()
    out = {}
    for f, meta in FACTORS.items():
        if meta["binary"]:
            y1 = simulate(noise, cfg, {f: 1.0})["delay_days"].to_numpy()
            y0 = simulate(noise, cfg, {f: 0.0})["delay_days"].to_numpy()
            out[f] = float(np.mean(y1 - y0))
        else:
            shift = meta["shift"]
            y = simulate(noise, cfg, {f: (lambda x, s=shift: x + s)})["delay_days"].to_numpy()
            out[f] = float(np.mean(y - base))
    return pd.Series(out, name="true_effect")
