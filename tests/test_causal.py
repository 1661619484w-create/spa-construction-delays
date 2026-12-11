from spa.causal import estimate_effects
from spa.generator import GenConfig, generate, true_effects


def test_dowhy_recovers_effects_in_ideal_conditions():
    cfg = GenConfig(n=5000, n_latent=0, nonlinear=False)
    obs, _ = generate(cfg, 3)
    est = estimate_effects(obs, use_dml=False)
    te = true_effects(cfg, n_sim=50_000)
    for f in ["payment_delay_days", "change_orders", "weather_downtime_days", "winter_end"]:
        assert abs(est.loc[f, "dowhy"] - te[f]) / abs(te[f]) < 0.15, f
    assert est.loc["ext_agreements", "dowhy"] == 0.0


def test_naive_estimate_is_biased_for_consequence():
    obs, _ = generate(GenConfig(n=2000), 4)
    est = estimate_effects(obs, use_dml=False)
    assert est.loc["ext_agreements", "naive"] > 10  # корреляция есть, причинного эффекта нет
