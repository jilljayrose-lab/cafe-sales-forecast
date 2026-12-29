"""Clean the sales file, pick the best Prophet settings, test them, and save a 30 day forecast."""
import itertools
import json
import logging

import holidays
import numpy as np
import pandas as pd
from prophet import Prophet

HORIZON = 30
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


def clean(raw):
    """Return one row per day plus a count of what was fixed."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    report = {"raw_rows": len(df), "duplicates": int(df.duplicated("date").sum())}
    df = df.drop_duplicates("date").set_index("date").sort_index()

    # A normal order is about $7, so a day averaging over 3x the median is a typing error
    ticket = df["sales"] / df["orders"]
    wrong = ticket > 3 * ticket.median()
    report |= {"blank_sales": int(df["sales"].isna().sum()), "typing_errors": int(wrong.sum())}
    df.loc[wrong, "sales"] = float("nan")

    full = df.asfreq("D")
    report["missing_days"] = len(full) - len(df)
    # Days with no row: use the same weekday one week either side
    weekly = full.groupby(full.index.day_of_week)["orders"]
    full["orders"] = weekly.transform(lambda x: x.interpolate(limit_direction="both")).round().astype(int)
    # Sales can then be estimated from the order count
    gaps = full["sales"].isna()
    full.loc[gaps, "sales"] = (full["orders"] * ticket.median()).round(2)
    full["filled"] = gaps
    report["clean_rows"] = len(full)
    return full.reset_index(), report


def add_holiday(df, country="US"):
    years = range(df["ds"].min().year, df["ds"].max().year + 1)
    days = holidays.country_holidays(country, years=years)
    return df.assign(holiday=[int(d in days) for d in df["ds"]])


def fit_predict(train, horizon=HORIZON, cps=0.05, mode="additive", use_holiday=True):
    """train has columns ds, y. Yearly seasonality is off: one year of data cannot show a repeat."""
    # One shared holiday effect, because each holiday appears only once in a year
    m = Prophet(changepoint_prior_scale=cps, seasonality_mode=mode, weekly_seasonality=True,
                yearly_seasonality=False, daily_seasonality=False, interval_width=0.8)
    if use_holiday:
        m.add_regressor("holiday", standardize=False)
    np.random.seed(0)  # Prophet samples its range at random; this keeps runs identical
    m.fit(add_holiday(train))
    future = add_holiday(m.make_future_dataframe(horizon, include_history=False))
    return m.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]


def mae(actual, predicted):
    return float(abs(actual.to_numpy() - predicted.to_numpy()).mean())


def baseline(train, horizon=HORIZON):
    """Average of the last four matching weekdays."""
    last = train.tail(28).groupby(train["ds"].dt.day_of_week)["y"].mean()
    days = pd.date_range(train["ds"].max() + pd.Timedelta(days=1), periods=horizon)
    return pd.Series(days.day_of_week.map(last))


def main():
    cleaned, report = clean(pd.read_csv("data/sales.csv"))
    cleaned.to_csv("data/sales_clean.csv", index=False)
    df = cleaned.rename(columns={"date": "ds", "sales": "y"})[["ds", "y"]]

    # The last 30 days stay hidden until the settings are chosen
    dev, test = df.iloc[:-HORIZON], df.iloc[-HORIZON:]
    folds = [(dev.iloc[:end - HORIZON], dev.iloc[end - HORIZON:end])
             for end in (len(dev) - 60, len(dev) - 30, len(dev))]
    results = []
    for cps, mode, hol in itertools.product([0.01, 0.05, 0.2, 0.5], ["additive", "multiplicative"], [False, True]):
        params = {"cps": cps, "mode": mode, "use_holiday": hol}
        scores = [mae(v["y"], fit_predict(t, **params)["yhat"]) for t, v in folds]
        results.append({**params, "val_mae": round(sum(scores) / len(scores), 2)})
    results.sort(key=lambda r: r["val_mae"])
    best = {k: results[0][k] for k in ("cps", "mode", "use_holiday")}

    pred = fit_predict(dev, **best)
    base = baseline(dev)
    inside = test["y"].reset_index(drop=True).between(pred["yhat_lower"], pred["yhat_upper"])
    pd.DataFrame({"date": test["ds"].to_numpy(), "actual": test["y"].to_numpy(),
                  "prophet": pred["yhat"].round(2), "baseline": base.round(2)}
                 ).to_csv("data/backtest.csv", index=False)
    forecast = fit_predict(df, **best)
    forecast.columns = ["date", "forecast", "low", "high"]
    forecast = forecast.round({"forecast": 2, "low": 2, "high": 2})
    forecast.to_csv("data/forecast.csv", index=False)

    metrics = {
        "cleaning": report, "tuning": results, "best": best,
        "test_mae": round(mae(test["y"], pred["yhat"]), 2),
        "test_mae_default": round(mae(test["y"], fit_predict(dev, use_holiday=False)["yhat"]), 2),
        "baseline_mae": round(mae(test["y"], base), 2),
        "test_mean_sales": round(float(test["y"].mean()), 2),
        "interval_coverage": round(float(inside.mean()), 3),
    }
    with open("data/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
