"""Make a synthetic year of daily cafe sales, with the kind of mistakes a real till export has."""
import argparse

import holidays
import numpy as np
import pandas as pd


def generate(start="2025-12-29", days=365, seed=42, base_orders=140, weekend_boost=0.35,
             holiday_effect=-0.40, growth=0.12, country="US"):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days)
    closures = holidays.country_holidays(country, years=range(dates[0].year, dates[-1].year + 1))

    weekday = np.array([-0.12, -0.08, -0.04, 0.0, 0.10, weekend_boost, weekend_boost * 0.7])
    orders = base_orders * (1 + weekday[dates.day_of_week])
    orders = orders * (1 + growth * np.arange(days) / 365)
    # Quieter in summer, busier in winter
    orders = orders * (1 + 0.08 * np.cos(2 * np.pi * (dates.day_of_year - 15) / 365))
    orders = orders * np.where([d in closures for d in dates], 1 + holiday_effect, 1)
    orders = rng.poisson(orders * rng.normal(1, 0.07, days).clip(0.5, 1.5))
    sales = (orders * rng.normal(6.8, 0.25, days)).round(2)
    clean = pd.DataFrame({"date": dates, "orders": orders, "sales": sales})

    # Mess it up: 5 blank sales, 3 missing days, 2 totals typed with an extra zero, 4 duplicate rows
    raw = clean.copy()
    bad = rng.choice(np.arange(1, days - 1), 10, replace=False)
    raw.loc[bad[:5], "sales"] = np.nan
    raw.loc[bad[5:7], "sales"] *= 10
    raw = raw.drop(index=bad[7:])
    raw = pd.concat([raw, raw.sample(4, random_state=seed)]).sort_values("date")
    return raw.reset_index(drop=True), clean


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", default="2025-12-29")
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base-orders", type=float, default=140)
    p.add_argument("--weekend-boost", type=float, default=0.35)
    p.add_argument("--holiday-effect", type=float, default=-0.40)
    p.add_argument("--growth", type=float, default=0.12)
    p.add_argument("--country", default="US")
    p.add_argument("--out", default="data/sales.csv")
    args = vars(p.parse_args())
    out = args.pop("out")
    raw, _ = generate(**args)
    raw.to_csv(out, index=False)
    print(f"Wrote {len(raw)} rows to {out}")
