"""Синтетический ПРИМЕР файла в формате выгрузки реестра контрактов ЕИС — только для проверки разбора.

Реальных данных в нём нет: ИНН и номера начинаются с «00» (таких не бывает), заказчики и
подрядчики обезличены. Формат как у выгрузки: Windows-1251, разделитель «;», ИНН с апострофом,
цена текстом с пробелами и запятой, одна строка — позиция сметы.
Запуск: python scripts/make_eis_example.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spa.config import EIS_EXAMPLE_PATH  # noqa: E402


def money(x: float) -> str:
    return f"{x:,.2f}".replace(",", " ").replace(".", ",")


def main(n_contracts: int = 60, seed: int = 7):
    rng = np.random.default_rng(seed)
    suppliers = [f"'00{rng.integers(10**7, 10**8)}" for _ in range(18)]
    rows = []
    for i in range(n_contracts):
        reg = f"'00{rng.integers(10**16, 10**17)}"
        okpd = rng.choice(["42.11.20.000", "41.20.40.000", "42.21.12.000", "41.20.10.000"], p=[.55, .2, .15, .1])
        price = float(np.exp(rng.normal(np.log(60e6), 1.0)))
        start = pd.Timestamp("2024-01-15") + pd.Timedelta(days=int(rng.integers(0, 700)))
        months = int(rng.choice([3, 5, 7, 9, 12, 18], p=[.1, .2, .2, .2, .2, .1]))
        end = start + pd.DateOffset(months=months)
        if rng.random() < 0.35:  # окончание к концу бюджетного года
            end = pd.Timestamp(year=end.year, month=12, day=int(rng.integers(1, 26)))
            if end <= start:
                end = start + pd.DateOffset(months=6)
        npos = int(rng.integers(1, 6))
        w = rng.dirichlet(np.ones(npos))
        for k in range(npos):
            rows.append({
                "Реестровый номер контракта": reg,
                "Статус контракта": rng.choice(["Исполнение", "Исполнение завершено"]),
                "Заказчик: наименование": f"Заказчик-{rng.integers(1, 15):02d} (пример)",
                "Заказчик: ИНН": f"'00{rng.integers(10**7, 10**8)}",
                "Дата заключения контракта": (start - pd.Timedelta(days=int(rng.integers(3, 20)))).strftime("%d.%m.%Y"),
                "Дата начала исполнения контракта": start.strftime("%d.%m.%Y"),
                "Дата окончания исполнения контракта": end.strftime("%d.%m.%Y"),
                "Цена контракта": money(price),
                "Поставщик: наименование": f"Подрядчик-{suppliers.index(s) + 1:02d} (пример)" if (s := rng.choice(suppliers)) else "",
                "Поставщик: ИНН": s,
                "Объект закупки: наименование": f"Позиция сметы {k + 1}",
                "Объект закупки: код ОКПД2": okpd,
                "Объект закупки: сумма": money(price * w[k]),
                "Источник финансирования": rng.choice(["Местный бюджет", "Бюджет субъекта РФ", ""], p=[.5, .35, .15]),
            })
    df = pd.DataFrame(rows)
    EIS_EXAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(EIS_EXAMPLE_PATH, sep=";", index=False, encoding="cp1251")
    print(len(df), "строк,", df["Реестровый номер контракта"].nunique(), "контрактов →", EIS_EXAMPLE_PATH)


if __name__ == "__main__":
    main()
