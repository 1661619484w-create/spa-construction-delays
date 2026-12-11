import joblib
import numpy as np
import pandas as pd

from spa.config import CLEAN_PATH, EIS_EXAMPLE_PATH, FEATURES, MODELS_DIR
from spa.eis import aggregate_contracts, guess_mapping, read_any


def test_saved_models_predict():
    df = pd.read_csv(CLEAN_PATH, parse_dates=["planned_start", "planned_end", "actual_end", "record_date"]).head(5)
    bundle = joblib.load(MODELS_DIR / "delay_model.joblib")
    pred = bundle["model"].predict(df[FEATURES])
    assert np.isfinite(pred).all() and len(pred) == 5


def test_eis_example_parsed():
    raw = read_any(EIS_EXAMPLE_PATH.read_bytes(), EIS_EXAMPLE_PATH.name)
    mapping = guess_mapping(raw.columns)
    assert all(mapping[k] for k in ["contract_id", "price", "start", "end", "supplier_inn", "okpd2"])
    contracts, log = aggregate_contracts(raw, mapping)
    assert log["contracts"] == 60 and contracts["price"].gt(0).all()
    assert contracts["supplier_inn"].str.startswith("00").all()  # ИНН без апострофа и без потери нулей
