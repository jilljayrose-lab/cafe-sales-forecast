# Cafe Sales Forecast

A dashboard that predicts a small cafe's daily sales for the next 30 days, so the owner can plan stock and staff. The sales data is synthetic.

- Live dashboard: https://cafe-sales-forecast.plotly.app/

![Dashboard](docs/dashboard.png)

## Files

| File | What it does |
|---|---|
| `generate_data.py` | Makes a year of daily sales, including typical data entry mistakes |
| `model.py` | Cleans the data, chooses Prophet settings, tests them, saves the forecast |
| `app.py` | Plotly Dash dashboard with a date filter and CSV download |
| `test_project.py` | Tests |
| `data/sales.csv` | Sample raw data |
| `data/sales_clean.csv`, `forecast.csv`, `backtest.csv`, `metrics.json` | Saved results the dashboard reads |

## Run it

Needs Python 3.12 or newer. Built and tested on 3.13.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-train.txt
python generate_data.py
python model.py
python app.py                    # open http://127.0.0.1:8050
pytest
```

## Data generation

Each day starts from a base number of orders, then gets a weekday pattern, slow growth, a mild winter peak, a drop on US public holidays and random noise. The script then adds 5 blank sales figures, 2 totals with an extra zero, 3 missing days and 4 duplicate rows.

Change the pattern from the command line, for example:

```
python generate_data.py --weekend-boost 0.5 --holiday-effect -0.6 --seed 7
```

Run `python generate_data.py --help` for all options. `--country` changes the holidays in the data; set the same country in `add_holiday` in `model.py`. Run `model.py` again after changing the data.

## Model

Prophet with a weekly pattern, a trend and one shared holiday effect. `model.py` tries 16 settings on three 30 day periods, keeps the one with the lowest average error, then tests it once on the final 30 days.

| Method | Average error per day (MAE) |
|---|---|
| Tuned Prophet | $125.40 |
| Default Prophet | $143.89 |
| Average of the last 4 matching weekdays | $147.36 |

Limits: one year of data is too short to learn a yearly pattern. The 80% range held only 67% of the test days, so treat it as a little too narrow.

## Deployment

The live dashboard runs on Plotly Cloud's free plan:

1. Sign in at https://cloud.plotly.com and select Publish.
2. Drag in all the files and folders from this project.
3. Set the main file to `app.py` and Python to 3.13, then select Save & publish.

`render.yaml` is included for hosting on Render instead, which may ask for a payment card.

The server installs only `requirements.txt`. Prophet is not needed there because the forecast is already saved.
