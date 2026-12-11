"""Пакетная проверка контрактов из выгрузки ЕИС (zakupki.gov.ru) или из таблицы проектов.

Выгрузки бывают в CSV (cp1251 или UTF-8, разделитель «;») и XLSX; одна строка — позиция сметы,
поэтому позиции сводятся в контракт. Названия столбцов определяются по ключевым словам,
сопоставление можно поправить вручную в приложении.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

FIELDS = {
    "contract_id": ("Реестровый номер контракта", ["реестровый номер", "номер контракта", "рег. номер", "reg_id"]),
    "price": ("Цена контракта, ₽", ["цена контракта", "цена", "сумма контракта"]),
    "start": ("Дата заключения / начала исполнения", ["дата начала исполнения", "дата заключения", "начало"]),
    "end": ("Плановая дата окончания исполнения", ["дата окончания исполнения", "срок исполнения", "окончани",
                                                   "плановая дата"]),
    "supplier_inn": ("ИНН поставщика (подрядчика)", ["поставщик: инн", "инн поставщика", "инн подрядчика",
                                                     "инн исполнителя"]),
    "okpd2": ("Код ОКПД2", ["окпд2", "окпд"]),
    "customer": ("Заказчик", ["заказчик: наименование", "наименование заказчика", "заказчик"]),
    "object": ("Объект закупки", ["объект закупки: наименование", "объект закупки", "наименование объекта",
                                  "предмет контракта"]),
    "status": ("Статус контракта", ["статус контракта", "статус"]),
}
OKPD_TO_TYPE_DEFAULT = {"41": "Социальные", "42": "Дороги и мосты"}
# если в выгрузке нет ОКПД2 — тип объекта по наименованию объекта закупки (порядок правил важен)
TYPE_RULES = [
    ("Дороги и мосты", r"дорог|мост|путепровод|тротуар|улиц|проспект|набережн"),
    ("Промышленные", r"котельн|очистн|водопровод|водоподготов|канализац|теплосет|тепловой сет|теплоснабж|"
                     r"электроснабж|насосн|коллектор|кнс"),
    ("Социальные", r"школ|детск|сад|образоват|больниц|поликлин|здравоохран|диспансер|спорт|культур|музе|"
                   r"библиотек|университет|техникум|колледж|социальн"),
    ("Жилые дома", r"жилого дома|жилых дом|многоквартир|мкд"),
]


def infer_type(name: str, default: str) -> str:
    low = str(name).lower()
    for obj_type, pattern in TYPE_RULES:
        if re.search(pattern, low):
            return obj_type
    return default


def read_any(data: bytes, filename: str) -> pd.DataFrame:
    """Читает CSV/XLSX как текст; кодировка и разделитель определяются автоматически."""
    if filename.lower().endswith((".xlsx", ".xlsm")):
        return pd.read_excel(io.BytesIO(data), dtype=str)
    for enc in ("utf-8-sig", "cp1251"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Не удалось определить кодировку файла (ожидается UTF-8 или Windows-1251)")
    first = text.splitlines()[0] if text else ""
    sep = ";" if first.count(";") >= first.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False, na_values=[""])


def guess_mapping(columns) -> dict[str, str | None]:
    low = {c: str(c).lower().replace("ё", "е") for c in columns}
    out = {}
    for field, (_, keys) in FIELDS.items():
        out[field] = None
        for k in keys:  # ключи упорядочены от точного к общему
            hit = [c for c, l in low.items() if k in l and c not in out.values()]
            if hit:
                out[field] = hit[0]
                break
    return out


def to_number(s: pd.Series) -> pd.Series:
    t = (s.astype(str).str.replace(" ", "", regex=False).str.replace(" ", "", regex=False)
         .str.replace("'", "", regex=False).str.replace(",", ".", regex=False))
    t = t.str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(t, errors="coerce")


def to_text_id(s: pd.Series) -> pd.Series:
    """ИНН и реестровые номера — строки: без апострофа и без потери ведущих нулей."""
    return s.astype(str).str.strip().str.lstrip("'").str.replace(r"\.0$", "", regex=True)


def to_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str.strip(), dayfirst=True, errors="coerce")


def aggregate_contracts(raw: pd.DataFrame, mapping: dict) -> tuple[pd.DataFrame, dict]:
    need = ["contract_id", "price", "start", "end"]
    missing = [FIELDS[f][0] for f in need if not mapping.get(f)]
    if missing:
        raise ValueError("Не сопоставлены обязательные столбцы: " + ", ".join(missing))
    d = pd.DataFrame({
        "contract_id": to_text_id(raw[mapping["contract_id"]]),
        "price": to_number(raw[mapping["price"]]),
        "start": to_date(raw[mapping["start"]]),
        "end": to_date(raw[mapping["end"]]),
    })
    d["supplier_inn"] = to_text_id(raw[mapping["supplier_inn"]]) if mapping.get("supplier_inn") else np.nan
    d["okpd2"] = raw[mapping["okpd2"]].astype(str).str.extract(r"(\d{2})", expand=False) if mapping.get("okpd2") else np.nan
    d["customer"] = raw[mapping["customer"]] if mapping.get("customer") else np.nan
    d["object"] = raw[mapping["object"]] if mapping.get("object") else np.nan
    d["status"] = raw[mapping["status"]] if mapping.get("status") else np.nan
    g = d.groupby("contract_id", sort=False)
    c = pd.DataFrame({
        "price": g["price"].max(), "start": g["start"].min(), "end": g["end"].max(),
        "supplier_inn": g["supplier_inn"].first(), "customer": g["customer"].first(),
        "object": g["object"].first(), "status": g["status"].first(),
        "okpd2": g["okpd2"].agg(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan),
        "positions": g.size(),
    }).reset_index()
    bad = c["price"].isna() | c["start"].isna() | c["end"].isna() | (c["end"] <= c["start"])
    log = {"rows": len(raw), "contracts": len(c), "dropped_invalid": int(bad.sum())}
    c = c[~bad].reset_index(drop=True)
    # опыт подрядчика по выгрузке: сколько его контрактов началось раньше этого (будущее не используется)
    c = c.sort_values("start").reset_index(drop=True)
    c["supplier_prior_contracts"] = c.groupby("supplier_inn").cumcount() if c["supplier_inn"].notna().any() else 0
    return c, log


def ex_ante_features(contracts: pd.DataFrame, region: str, okpd_map: dict, default_type: str) -> pd.DataFrame:
    f = pd.DataFrame(index=contracts.index)
    by_okpd = contracts["okpd2"].map(okpd_map)
    by_name = contracts["object"].apply(lambda x: infer_type(x, default_type)) if contracts["object"].notna().any() \
        else pd.Series(default_type, index=contracts.index)
    f["object_type"] = by_okpd.fillna(by_name)
    f["contract_type"] = "гос"
    f["region"] = region
    f["budget_mln"] = (contracts["price"] / 1e6).round(2)
    f["planned_duration_days"] = (contracts["end"] - contracts["start"]).dt.days
    f["winter_end"] = contracts["end"].dt.month.isin([12, 1, 2]).astype(int)
    f["budget_per_month"] = (f["budget_mln"] / (f["planned_duration_days"] / 30.44)).round(2)
    return f
