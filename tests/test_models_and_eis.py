import joblib
import numpy as np
import pandas as pd

from spa.config import CLEAN_PATH, EIS_DATA_PATH, FEATURES, MODELS_DIR
from spa.eis import aggregate_contracts, ex_ante_features, guess_mapping, read_any


def test_saved_models_predict():
    df = pd.read_csv(CLEAN_PATH, parse_dates=["planned_start", "planned_end", "actual_end", "record_date"]).head(5)
    bundle = joblib.load(MODELS_DIR / "delay_model.joblib")
    pred = bundle["model"].predict(df[FEATURES])
    assert np.isfinite(pred).all() and len(pred) == 5


def test_eis_registry_export_parsed():
    raw = read_any(EIS_DATA_PATH.read_bytes(), EIS_DATA_PATH.name)
    mapping = guess_mapping(raw.columns)
    assert all(mapping[k] for k in ["contract_id", "price", "start", "end", "customer", "object", "status"])
    contracts, log = aggregate_contracts(raw, mapping)
    assert log["contracts"] == 211 and contracts["price"].ge(5e6).all()
    assert contracts["contract_id"].str.len().eq(19).all()  # реестровый номер — строка из 19 цифр
    feats = ex_ante_features(contracts, "Северо-Запад", {}, "Социальные")
    assert (feats["planned_duration_days"] > 0).all() and feats["object_type"].nunique() >= 3
