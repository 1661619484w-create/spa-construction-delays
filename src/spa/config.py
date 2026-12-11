"""Общие константы проекта: пути, справочники, списки признаков, подписи на русском."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "projects_raw.csv"
CLEAN_PATH = DATA_DIR / "processed" / "projects_clean.csv"
EIS_DATA_PATH = DATA_DIR / "eis" / "zakupki_kaliningrad_construction_2026-12-11.csv"  # реальная выгрузка реестра ЕИС
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

SEED = 42

# --- справочники генератора ---------------------------------------------------------------
OBJECT_TYPES = ["Жилые дома", "Коммерческие", "Дороги и мосты", "Социальные", "Промышленные"]
OBJECT_TYPE_P = [0.42, 0.22, 0.16, 0.125, 0.075]
REGIONS = ["Центр", "Северо-Запад", "Юг", "Поволжье", "Урал", "Сибирь и ДВ"]
REGION_P = [0.27, 0.15, 0.17, 0.17, 0.11, 0.13]
CONTRACT_TYPES = ["гос", "частный"]

# --- признаки ------------------------------------------------------------------------------
TARGET = "delay_days"
CAT_FEATURES = ["object_type", "contract_type", "region"]
NUM_FEATURES = [
    "budget_mln",
    "planned_duration_days",
    "budget_per_month",
    "winter_end",
    "contractor_exp_years",
    "new_firm",
    "payment_delay_days",
    "change_orders",
    "supply_disruptions",
    "weather_downtime_days",
]
FEATURES = CAT_FEATURES + NUM_FEATURES  # 13 признаков полной модели
# признаки, известные уже при заключении контракта (есть в выгрузке ЕИС)
EX_ANTE_FEATURES = [
    "object_type",
    "contract_type",
    "region",
    "budget_mln",
    "planned_duration_days",
    "budget_per_month",
    "winter_end",
]
LEAKAGE_FEATURE = "ext_agreements"  # допсоглашения о переносе срока: появляются из-за задержки

RISK_THRESHOLD_DAYS = 90  # флаг «задержка > 90 дней»

LABELS = {
    "object_type": "Тип объекта",
    "contract_type": "Тип контракта",
    "region": "Макрорегион",
    "budget_mln": "Бюджет, млн ₽",
    "planned_duration_days": "Плановая длительность, дн",
    "budget_per_month": "Бюджет в месяц, млн ₽",
    "winter_end": "Сдача зимой (дек–фев)",
    "contractor_exp_years": "Опыт подрядчика, лет",
    "new_firm": "Новая фирма (< 1 года)",
    "payment_delay_days": "Задержки оплат, дн",
    "change_orders": "Изменения проекта, шт",
    "supply_disruptions": "Перебои поставок, шт",
    "weather_downtime_days": "Погодный простой, дн",
    "ext_agreements": "Допсоглашения о переносе срока, шт",
    "is_gov": "Госконтракт",
    "delay_days": "Задержка сдачи, дн",
}

# Факторы, для которых сравниваются причинные эффекты и показатели важности.
# shift — величина интервенции do(X := X + shift); для бинарных — сравнение do(X=1) и do(X=0).
FACTORS = {
    "payment_delay_days": {"label": "Задержки оплат", "shift": 30, "unit": "+30 дн", "binary": False},
    "change_orders": {"label": "Изменения проекта", "shift": 1, "unit": "+1 шт", "binary": False},
    "supply_disruptions": {"label": "Перебои поставок", "shift": 1, "unit": "+1 шт", "binary": False},
    "weather_downtime_days": {"label": "Погодный простой", "shift": 10, "unit": "+10 дн", "binary": False},
    "contractor_exp_years": {"label": "Опыт подрядчика", "shift": 5, "unit": "+5 лет", "binary": False},
    "winter_end": {"label": "Сдача зимой", "shift": 1, "unit": "да / нет", "binary": True},
    "is_gov": {"label": "Госконтракт", "shift": 1, "unit": "гос / частный", "binary": True},
    "ext_agreements": {"label": "Допсоглашения о сроке", "shift": 1, "unit": "+1 шт", "binary": False},
}
