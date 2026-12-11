from spa.prep import build_raw_sample, clean, run_checks


def test_cleaning_pipeline_counts_and_checks():
    raw = build_raw_sample(seed=42)
    assert len(raw) == 1000
    df, log = clean(raw)
    assert log["duplicates_removed"] == 23
    assert log["date_errors_removed"] == 21
    assert len(df) == 956
    assert run_checks(df)["Пройдена"].all()
    assert 0.65 < (df["delay_days"] > 0).mean() < 0.76
