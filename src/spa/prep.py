"""Исходная выборка проектов (с типичными дефектами источников) и её подготовка: очистка, признаки, автопроверки."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import OBJECT_TYPES, REGIONS
from .generator import GenConfig, generate

RAW_COLUMNS = [
    "project_id", "object_type", "contract_type", "region", "budget_mln", "contractor_exp_years",
    "payment_delay_days", "change_orders", "supply_disruptions", "weather_downtime_days",
    "ext_agreements", "planned_start", "planned_end", "actual_end", "record_date",
]
OLD_NAMES = {"object_type": {"МКД": "Жилые дома"}, "region": {"ЦФО": "Центр"}}
MISSING_RATES = {  # доли пропусков в сырой выгрузке (как в описании данных)
    "budget_mln": 0.019, "change_orders": 0.033, "weather_downtime_days": 0.061,
    "payment_delay_days": 0.080, "contractor_exp_years": 0.096, "supply_disruptions": 0.197,
}


def build_raw_sample(seed: int = 42, n_unique: int = 977) -> pd.DataFrame:
    """Выборка «как из источника»: пропуски, дубли, ошибки дат, единицы, старые справочники."""
    rng = np.random.default_rng(seed + 1)
    obs, _ = generate(GenConfig(n=n_unique), seed)
    df = obs.copy()
    df.insert(0, "project_id", [f"P{i:04d}" for i in range(1, n_unique + 1)])
    df["planned_start"] = df["planned_end"] - pd.to_timedelta(df["planned_duration_days"], unit="D")
    df["actual_end"] = df["planned_end"] + pd.to_timedelta(df["delay_days"], unit="D")
    df["record_date"] = df["actual_end"] + pd.to_timedelta(rng.integers(1, 60, len(df)), unit="D")

    # пропуски: «перебои не было» не записывают → пусто только там, где перебоев нет (MNAR)
    for col, rate in MISSING_RATES.items():
        k = int(round(rate * n_unique))
        pool = df.index[df[col] == 0] if col == "supply_disruptions" else df.index
        idx = rng.choice(pool, size=min(k, len(pool)), replace=False)
        df.loc[idx, col] = np.nan
    # недопустимые значения (8)
    bad = rng.choice(df.index, size=8, replace=False)
    df.loc[bad[:3], "contractor_exp_years"] = -5.0
    df.loc[bad[3:6], "weather_downtime_days"] = -3.0
    df.loc[bad[6:], "change_orders"] = 999.0
    # бюджет в тысячах рублей вместо миллионов (27)
    th = rng.choice(df.index[df["budget_mln"].notna()], size=27, replace=False)
    df.loc[th, "budget_mln"] = df.loc[th, "budget_mln"] * 1000
    # старые названия справочников (38)
    old = rng.choice(df.index[(df["object_type"] == "Жилые дома") | (df["region"] == "Центр")], size=38, replace=False)
    for i in old:
        if df.at[i, "object_type"] == "Жилые дома":
            df.at[i, "object_type"] = "МКД"
        else:
            df.at[i, "region"] = "ЦФО"
    # ошибки в датах (21): опечатка в годе фактической сдачи и «сдача раньше начала»
    err = rng.choice(df.index, size=21, replace=False)
    df.loc[err[:11], "actual_end"] = df.loc[err[:11], "actual_end"] + pd.DateOffset(years=100)
    df.loc[err[11:], "actual_end"] = df.loc[err[11:], "planned_start"] - pd.to_timedelta(30, unit="D")
    # дубли (23): повторная выгрузка тех же записей
    dup = df.loc[rng.choice(df.index, size=23, replace=False)]
    raw = pd.concat([df, dup], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return raw[RAW_COLUMNS]


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Правила очистки. Возвращает чистую таблицу и журнал: что и сколько исправлено."""
    log: dict[str, int] = {"rows_raw": len(raw)}
    df = raw.copy()
    for col in ["planned_start", "planned_end", "actual_end", "record_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    # 1) единые справочники
    log["renamed_reference"] = int(sum(df[c].isin(m.keys()).sum() for c, m in OLD_NAMES.items()))
    for col, mapping in OLD_NAMES.items():
        df[col] = df[col].replace(mapping)
    # 2) дубли
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log["duplicates_removed"] = before - len(df)
    assert df["project_id"].is_unique
    # 3) цель = факт − план; ошибки дат убираем (цель из них считается)
    df["delay_days"] = (df["actual_end"] - df["planned_end"]).dt.days
    bad_dates = (df["actual_end"] < df["planned_start"]) | (df["delay_days"] > 1500) | (df["delay_days"] < -365)
    log["date_errors_removed"] = int(bad_dates.sum())
    df = df[~bad_dates].reset_index(drop=True)
    # 4) единицы: бюджет в тысячах → миллионы
    th = df["budget_mln"] > 25_000
    log["budget_units_fixed"] = int(th.sum())
    df.loc[th, "budget_mln"] = df.loc[th, "budget_mln"] / 1000
    # 5) недопустимые значения → пропуск
    invalid = 0
    for col, hi in [("contractor_exp_years", 60), ("weather_downtime_days", 365), ("change_orders", 50),
                    ("payment_delay_days", 365), ("supply_disruptions", 50)]:
        m = (df[col] < 0) | (df[col] > hi)
        invalid += int(m.sum())
        df.loc[m, col] = np.nan
    log["invalid_to_missing"] = invalid
    # 6) «перебоев не было» не записывают → пусто = 0
    log["disruptions_filled_zero"] = int(df["supply_disruptions"].isna().sum())
    df["supply_disruptions"] = df["supply_disruptions"].fillna(0)
    # 7) признаки (только то, что известно до плановой сдачи)
    df["planned_duration_days"] = (df["planned_end"] - df["planned_start"]).dt.days
    df["winter_end"] = df["planned_end"].dt.month.isin([12, 1, 2]).astype(int)
    df["budget_per_month"] = (df["budget_mln"] / (df["planned_duration_days"] / 30.44)).round(2)
    df["new_firm"] = (df["contractor_exp_years"] < 1).astype(int)
    df["is_gov"] = (df["contract_type"] == "гос").astype(int)
    df["end_year"] = df["planned_end"].dt.year
    log["rows_clean"] = len(df)
    log["rows_with_missing"] = int(df[["budget_mln", "contractor_exp_years", "payment_delay_days",
                                       "change_orders", "weather_downtime_days"]].isna().any(axis=1).sum())
    return df, log


def run_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Автопроверки подготовленной таблицы (все должны быть пройдены)."""
    checks = [
        ("ID проекта уникальны", df["project_id"].is_unique),
        ("Справочники приведены", set(df["object_type"]) <= set(OBJECT_TYPES) and set(df["region"]) <= set(REGIONS)),
        ("Даты согласованы: начало < плановая сдача", bool((df["planned_start"] < df["planned_end"]).all())),
        ("Цель определена для всех строк", bool(df["delay_days"].notna().all())),
        ("Задержка в допустимом диапазоне [−365; 1500]", bool(df["delay_days"].between(-365, 1500).all())),
        ("Нет отрицательных значений факторов", bool((df[["payment_delay_days", "change_orders", "supply_disruptions",
                                                           "weather_downtime_days", "contractor_exp_years"]] < 0).sum().sum() == 0)),
        ("Бюджет в млн ₽ (≤ 25 000)", bool((df["budget_mln"].dropna() <= 25_000).all())),
    ]
    return pd.DataFrame(checks, columns=["Проверка", "Пройдена"])
