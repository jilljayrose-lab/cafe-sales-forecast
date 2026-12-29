import pandas as pd

import app
import model
from generate_data import generate


def test_generator_is_repeatable_and_configurable():
    a, truth = generate(seed=1)
    b, _ = generate(seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert len(truth) == 365
    # Same seed, bigger weekend boost: Saturdays must go up
    _, busy = generate(seed=1, weekend_boost=0.8)
    sat = truth["date"].dt.day_of_week == 5
    assert busy.loc[sat, "sales"].mean() > truth.loc[sat, "sales"].mean()


def test_cleaning_fixes_every_planted_error():
    raw, truth = generate()
    cleaned, report = model.clean(raw)
    assert report == {"raw_rows": 366, "duplicates": 4, "blank_sales": 5, "typing_errors": 2,
                      "missing_days": 3, "clean_rows": 365}
    assert cleaned["sales"].notna().all() and cleaned["date"].is_unique
    good = ~cleaned["filled"]
    assert (cleaned.loc[good, "sales"] == truth.loc[good, "sales"]).all()
    error = (cleaned["sales"] - truth["sales"]).abs() / truth["sales"]
    assert error.max() < 0.35


def test_mae():
    assert model.mae(pd.Series([10, 20]), pd.Series([12, 16])) == 3


def test_forecast_covers_the_30_days_after_the_data():
    last = app.sales["date"].max()
    assert list(app.forecast["date"]) == list(pd.date_range(last + pd.Timedelta(days=1), periods=30))
    assert (app.forecast["low"] < app.forecast["high"]).all()


def test_model_beats_the_simple_method():
    assert app.metrics["test_mae"] < app.metrics["baseline_mae"]


def test_date_filter_changes_the_history_only():
    main, _, _ = app.update_charts("2026-06-01", "2026-06-30")
    assert len(main.data[0].x) == 30
    assert len(main.data[-1].x) == 30
    # Clearing the picker shows everything again
    assert len(app.update_charts(None, None)[0].data[0].x) == 365


def test_export_and_page_load():
    out = app.export_csv(1)
    assert out["filename"] == "forecast.csv" and out["content"].count("\n") == 31
    assert app.server.test_client().get("/").status_code == 200
