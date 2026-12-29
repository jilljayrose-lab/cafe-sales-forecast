"""Cafe sales dashboard. Reads the files model.py saved, so the server never has to train."""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html

DATA = Path(__file__).parent / "data"
sales = pd.read_csv(DATA / "sales_clean.csv", parse_dates=["date"])
forecast = pd.read_csv(DATA / "forecast.csv", parse_dates=["date"])
backtest = pd.read_csv(DATA / "backtest.csv", parse_dates=["date"])
metrics = json.loads((DATA / "metrics.json").read_text())

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#8a8a8a", "#191919"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def style(fig, title, legend=False):
    fig.update_layout(
        title=title, showlegend=legend, plot_bgcolor="white", paper_bgcolor="white",
        font={"family": "system-ui, Arial, sans-serif", "color": INK, "size": 13},
        margin={"l": 60, "r": 20, "t": 60, "b": 50}, hovermode="x unified", bargap=0.35,
        legend={"orientation": "h", "y": -0.15, "yanchor": "top", "x": 0, "traceorder": "normal"})
    fig.update_yaxes(gridcolor="#ececec", tickprefix="$", tickformat=",.0f", rangemode="tozero")
    fig.update_xaxes(showgrid=False, ticks="outside", ticklen=8, tickcolor="white")
    return fig


def forecast_chart(history):
    fig = go.Figure()
    fig.add_scatter(x=history["date"], y=history["sales"], name="Actual sales",
                    line={"color": BLUE, "width": 2}, hovertemplate="$%{y:,.0f}")
    fig.add_scatter(x=forecast["date"], y=forecast["high"], line={"width": 0},
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=forecast["date"], y=forecast["low"], line={"width": 0}, fill="tonexty",
                    fillcolor="rgba(244,114,48,0.2)", name="Likely range", hoverinfo="skip")
    fig.add_scatter(x=forecast["date"], y=forecast["forecast"], name="Forecast",
                    line={"color": ORANGE, "width": 2}, hovertemplate="$%{y:,.0f}")
    return style(fig, "Daily sales and the next 30 days", legend=True)


def weekday_chart(history):
    avg = history.groupby(history["date"].dt.day_of_week)["sales"].mean().reindex(range(7))
    fig = go.Figure(go.Bar(x=DAYS, y=avg, marker_color=BLUE, texttemplate="$%{y:,.0f}",
                           textposition="outside", cliponaxis=False, hoverinfo="skip"))
    return style(fig, "Average sales by weekday")


def month_chart(history):
    monthly = history.set_index("date")["sales"].resample("MS").agg(["mean", "size"])
    fig = go.Figure(go.Bar(x=monthly.index.strftime("%b %y"), y=monthly["mean"], marker_color=BLUE,
                           customdata=monthly["size"],
                           hovertemplate="$%{y:,.0f} a day over %{customdata} days<extra></extra>"))
    return style(fig, "Average daily sales by month")


def backtest_chart():
    fig = go.Figure()
    for col, name, colour, dash in [("actual", "Actual", BLUE, "solid"), ("prophet", "Prophet", ORANGE, "solid"),
                                    ("baseline", "4-week average", GREY, "dot")]:
        fig.add_scatter(x=backtest["date"], y=backtest[col], name=name, hovertemplate="$%{y:,.0f}",
                        line={"color": colour, "width": 2, "dash": dash})
    return style(fig, "Test on 30 unseen days", legend=True)


def card(label, value, note):
    return html.Div([html.Div(label, className="label"), html.Div(value, className="value"),
                     html.Div(note, className="note")], className="card")


total, recent = forecast["forecast"].sum(), sales["sales"].tail(30).sum()
busiest = forecast.loc[forecast["forecast"].idxmax()]
table = forecast.assign(day=forecast["date"].dt.strftime("%a"), date=forecast["date"].dt.strftime("%Y-%m-%d"))
table = table[["date", "day", "forecast", "low", "high"]].round(0)

app = Dash(__name__, title="Cafe Sales Forecast")
server = app.server
app.layout = html.Main([
    html.H1("Cafe Sales Forecast"),
    html.P("Synthetic sales data for a small cafe, with a Prophet forecast for the next 30 days."),
    html.Div([
        card("Next 30 days", f"${total:,.0f}", f"{total / recent - 1:+.1%} against the last 30 days"),
        card("Busiest day ahead", f"{busiest['date']:%a} {busiest['date'].day} {busiest['date']:%b}",
             f"about ${busiest['forecast']:,.0f}"),
        card("Typical error", f"${metrics['test_mae']:,.0f} a day",
             f"4-week average method: ${metrics['baseline_mae']:,.0f}"),
    ], className="cards"),
    html.Div([
        html.Label("Show history from", htmlFor="dates"),
        dcc.DatePickerRange(id="dates", min_date_allowed=sales["date"].min(), max_date_allowed=sales["date"].max(),
                            start_date=sales["date"].min(), end_date=sales["date"].max(),
                            display_format="D MMM YYYY"),
        html.Button("Download forecast CSV", id="export"),
        dcc.Download(id="download"),
    ], className="controls"),
    dcc.Graph(id="main-chart"),
    html.Div([dcc.Graph(id="weekday-chart"), dcc.Graph(id="month-chart")], className="pair"),
    dcc.Graph(id="backtest-chart", figure=backtest_chart()),
    html.H2("Forecast by day"),
    dash_table.DataTable(
        table.to_dict("records"),
        [{"name": n, "id": i} for n, i in
         [("Date", "date"), ("Day", "day"), ("Forecast ($)", "forecast"), ("Low ($)", "low"), ("High ($)", "high")]],
        page_size=10, style_table={"overflowX": "auto"}, style_cell={"fontFamily": "system-ui, Arial, sans-serif", "padding": "8px"},
        style_header={"fontWeight": "600"}),
])


@app.callback(Output("main-chart", "figure"), Output("weekday-chart", "figure"), Output("month-chart", "figure"),
              Input("dates", "start_date"), Input("dates", "end_date"))
def update_charts(start, end):
    history = sales[sales["date"].between(start or sales["date"].min(), end or sales["date"].max())]
    return forecast_chart(history), weekday_chart(history), month_chart(history)


@app.callback(Output("download", "data"), Input("export", "n_clicks"), prevent_initial_call=True)
def export_csv(_):
    return dcc.send_data_frame(forecast.to_csv, "forecast.csv", index=False)


if __name__ == "__main__":
    app.run()
