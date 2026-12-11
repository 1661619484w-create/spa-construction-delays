"""Причинный граф факторов нарушения сроков (по группам причин систематического обзора Zagia и др., 2026).

OBSERVED_EDGES — граф, который аналитик задаёт по литературе и экспертным знаниям (наблюдаемые переменные).
LATENT_EDGES — ненаблюдаемые общие причины, включаемые параметром генератора n_latent.
"""
from __future__ import annotations

import networkx as nx

OBSERVED_EDGES = [
    ("object_type", "is_gov"),
    ("object_type", "budget_mln"),
    ("object_type", "planned_duration_days"),
    ("object_type", "change_orders"),
    ("object_type", "supply_disruptions"),
    ("region", "budget_mln"),
    ("region", "weather_downtime_days"),
    ("budget_mln", "planned_duration_days"),
    ("budget_mln", "payment_delay_days"),
    ("budget_mln", "change_orders"),
    ("planned_duration_days", "weather_downtime_days"),
    ("planned_duration_days", "delay_days"),
    ("is_gov", "payment_delay_days"),
    ("is_gov", "change_orders"),
    ("is_gov", "winter_end"),
    ("is_gov", "delay_days"),
    ("is_gov", "ext_agreements"),
    ("winter_end", "weather_downtime_days"),
    ("winter_end", "delay_days"),
    ("contractor_exp_years", "supply_disruptions"),
    ("contractor_exp_years", "delay_days"),
    ("payment_delay_days", "supply_disruptions"),
    ("payment_delay_days", "delay_days"),
    ("change_orders", "delay_days"),
    ("supply_disruptions", "delay_days"),
    ("weather_downtime_days", "delay_days"),
    ("delay_days", "ext_agreements"),
]

LATENT_EDGES = {
    # 1-я ненаблюдаемая причина: финансовая дисциплина заказчика
    "U_client": [("U_client", "payment_delay_days"), ("U_client", "change_orders"), ("U_client", "delay_days")],
    # 2-я ненаблюдаемая причина: качество управления у подрядчика
    "U_contractor": [
        ("U_contractor", "contractor_exp_years"),
        ("U_contractor", "supply_disruptions"),
        ("U_contractor", "delay_days"),
    ],
}
LATENT_ORDER = ["U_client", "U_contractor"]

NODE_LABELS = {
    "object_type": "Тип объекта",
    "region": "Регион",
    "budget_mln": "Бюджет",
    "planned_duration_days": "Плановая\nдлительность",
    "is_gov": "Госконтракт",
    "winter_end": "Сдача зимой",
    "contractor_exp_years": "Опыт\nподрядчика",
    "payment_delay_days": "Задержки\nоплат",
    "change_orders": "Изменения\nпроекта",
    "supply_disruptions": "Перебои\nпоставок",
    "weather_downtime_days": "Погодный\nпростой",
    "delay_days": "ЗАДЕРЖКА",
    "ext_agreements": "Допсоглашения\nо сроке",
    "U_client": "U₁: дисциплина\nзаказчика",
    "U_contractor": "U₂: управление\nподрядчика",
}


def observed_graph() -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_edges_from(OBSERVED_EDGES)
    return g


def full_graph(n_latent: int = 2) -> nx.DiGraph:
    g = observed_graph()
    for name in LATENT_ORDER[:n_latent]:
        g.add_edges_from(LATENT_EDGES[name])
    assert nx.is_directed_acyclic_graph(g)
    return g


# Координаты узлов для рисунка (x — слева направо по «времени» проекта, y — сверху вниз)
POS = {
    "object_type": (0.0, 3.0),
    "region": (0.0, 0.6),
    "budget_mln": (1.2, 2.2),
    "is_gov": (1.2, 3.8),
    "planned_duration_days": (2.3, 1.4),
    "winter_end": (2.6, 4.2),
    "U_client": (2.6, 5.4),
    "contractor_exp_years": (2.3, -0.4),
    "U_contractor": (1.0, -1.2),
    "payment_delay_days": (3.8, 3.2),
    "change_orders": (3.8, 4.6),
    "supply_disruptions": (3.8, 0.6),
    "weather_downtime_days": (3.8, 1.9),
    "delay_days": (5.4, 2.5),
    "ext_agreements": (6.6, 3.6),
}
