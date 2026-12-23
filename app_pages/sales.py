import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.common import base_layout, colors, hbar, load_model, load_report, show
from ml.paths import PROCESSED
from ml.sales import WEEKLY, forecast, to_wide

report, models = load_report("sales"), load_model("sales")


@st.cache_data
def load_data():
    long = pd.read_csv(WEEKLY, parse_dates=["week"], dtype={"code": str})
    bt = pd.read_csv(PROCESSED / "sales_backtest.csv", parse_dates=["week"], dtype={"code": str})
    return long, bt


@st.cache_data
def next_weeks():
    return forecast(models, to_wide(load_data()[0]))


long, bt = load_data()
names = long.drop_duplicates("code").set_index("code")["product"]

st.title("How much will we sell next month?")
c1, c2 = st.columns([2, 1])
code = c1.selectbox("Product", names.index, format_func=lambda k: f"{names[k]} ({k})")
view = c2.segmented_control("Show", ["Next 4 weeks", "Past test"], default="Next 4 weeks") or "Next 4 weeks"

hist = long[long.code == code].set_index("week")["units"]
fc = (next_weeks() if view == "Next 4 weeks" else bt).query("code == @code").sort_values("week")
c = colors()

if view == "Next 4 weeks":
    a, b, d = st.columns(3)
    a.metric("Expected, next 4 weeks", f"{fc.expected.sum():,.0f} units")
    a_prev = hist.iloc[-4:].sum()
    b.metric("Sold in the last 4 weeks", f"{a_prev:,.0f} units")
    d.metric("Busiest likely week", f"{fc.high.max():,.0f} units",
             help="Top of the likely range. Useful for deciding how much stock to hold.")

fig = go.Figure()
fig.add_scatter(x=fc.week, y=fc.high, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
fig.add_scatter(x=fc.week, y=fc.low, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=c["band"],
                name="Likely range", hoverinfo="skip")
recent = hist.iloc[-40:]
fig.add_scatter(x=recent.index, y=recent, mode="lines", name="Actual sales", line=dict(color=c["blue"], width=2),
                hovertemplate="%{y:,.0f} sold<extra></extra>")
fig.add_scatter(x=fc.week, y=fc.expected, mode="lines+markers", name="Forecast",
                line=dict(color=c["orange"], width=2, dash="dash"), marker=dict(size=8), customdata=fc[["low", "high"]],
                hovertemplate="%{y:,.0f} forecast (%{customdata[0]:,.0f} to %{customdata[1]:,.0f})<extra></extra>")
base_layout(fig, 400, hovermode="x unified")
fig.update_yaxes(title="Units per week", rangemode="tozero")
show(fig, "forecast")
if view == "Past test":
    st.caption("Each 4-week block was forecast using only the sales known before it began.")

else:
    st.caption("The last two weeks drop because the shop almost stopped trading over Christmas the year before. "
               "The model has seen only one Christmas, so treat those weeks as a rough guide.")

with st.expander("See the numbers"):
    cols = ["week", "expected", "low", "high"] + (["actual"] if "actual" in fc else [])
    st.dataframe(fc[cols].round({"expected": 0, "low": 0, "high": 0}), hide_index=True, width="stretch",
                 column_config={"week": st.column_config.DateColumn("Week starting"), "expected": "Forecast",
                                "low": "Low", "high": "High", "actual": "Actual"})

st.divider()
st.header("How good is it?")
w = report["test_wape"]
a, b = st.columns(2, gap="large")
with a:
    st.subheader("Average error, 12 test weeks")
    show(hbar(list(w), list(w.values()), ".0%", 220), "wape")
    st.caption("Total error as a share of total sales, all 200 products. Lower is better.")
with b:
    st.subheader("What to watch for")
    st.markdown(
        f"- **It runs low.** Total forecasts were {-report['bias']['Gradient boosting']:.0%} under real sales in the "
        f"autumn test weeks, because Christmas demand rose fast. Order nearer the top of the range before a busy season.\n"
        f"- **The range held {report['share_inside_range']:.0%} of the time**, against a target of 80%.\n"
        f"- **Single products are hard.** Many buyers are wholesalers, and one large order can double a week.")
st.caption(f"Data runs from {report['first_week']} to {report['last_week']}, so the forecast covers December 2011.")
