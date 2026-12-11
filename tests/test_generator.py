import numpy as np
import pandas as pd

from spa.generator import GenConfig, generate, true_effects


def test_same_seed_same_data():
    a, _ = generate(GenConfig(n=300), 5)
    b, _ = generate(GenConfig(n=300), 5)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs():
    a, _ = generate(GenConfig(n=300), 5)
    b, _ = generate(GenConfig(n=300), 6)
    assert not a["delay_days"].equals(b["delay_days"])


def test_true_effects_linear_match_coefficients():
    te = true_effects(GenConfig(n_latent=0, nonlinear=False), n_sim=50_000)
    assert abs(te["change_orders"] - 11.0) < 0.6          # +1 изменение = 11 дн
    assert abs(te["weather_downtime_days"] - 16.0) < 0.6  # +10 дн простоя = 16 дн
    assert te["ext_agreements"] == 0.0                     # следствие задержки не влияет на неё


def test_missing_share_applied():
    obs, _ = generate(GenConfig(n=4000, missing_share=0.2), 1)
    share = obs["payment_delay_days"].isna().mean()
    assert 0.17 < share < 0.23
    assert "U_client" not in obs.columns  # латентные переменные аналитику не видны
