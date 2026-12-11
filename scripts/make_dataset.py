"""Шаг 1–2: сырая учебная выборка → очистка → признаки → автопроверки.

Запуск из корня проекта:  python scripts/make_dataset.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spa.config import CLEAN_PATH, RAW_PATH, REPORTS_DIR, SEED  # noqa: E402
from spa.prep import build_raw_sample, clean, run_checks  # noqa: E402
from spa.utils import file_sha256  # noqa: E402


def main():
    raw = build_raw_sample(seed=SEED)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(RAW_PATH, index=False, encoding="utf-8")
    raw_missing = raw.drop(columns=["project_id"]).isna().mean().round(3).to_dict()

    df, log = clean(raw)
    checks = run_checks(df)
    assert checks["Пройдена"].all(), checks
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False, encoding="utf-8")

    y = df["delay_days"]
    summary = {
        "log": log,
        "raw_missing_share": raw_missing,
        "raw_rows_with_missing_share": round(float(raw.drop(columns=["project_id"]).isna().any(axis=1).mean()), 3),
        "checks_passed": int(checks["Пройдена"].sum()),
        "checks_total": len(checks),
        "delayed_share": round(float((y > 0).mean()), 3),
        "median_delay": float(y.median()),
        "over_year": int((y > 365).sum()),
        "rows_by_year": df["end_year"].value_counts().sort_index().to_dict(),
        "clean_sha256": file_sha256(CLEAN_PATH),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "data_prep.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                                encoding="utf-8")
    checks.to_csv(REPORTS_DIR / "data_checks.csv", index=False, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
