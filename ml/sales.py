"""Weekly demand forecast for an online shop's best-selling products.

Run with:  python -m ml.sales
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ml.paths import MODELS, PROCESSED, RAW, REPORTS

HORIZON = 4          # weeks ahead
N_PRODUCTS = 200
TEST_WEEKS = 12
LAGS = 8
WEEKLY = PROCESSED / "weekly_sales.csv"


def build_weekly(path=RAW / "onlineretail2.rda") -> pd.DataFrame:
    """Turn a million invoice lines into weekly units for the top products."""
    import pyreadr
    df = next(iter(pyreadr.read_r(str(path)).values()))
    df["Invoice"], df["StockCode"] = df["Invoice"].astype(str), df["StockCode"].astype(str).str.upper()
    df = df[~df["Invoice"].str.startswith("C") & (df["Quantity"] > 0) & (df["Price"] > 0)]
    df = df[df["StockCode"].str.match(r"^\d{5}")]  # drops postage, fees and manual adjustments
    # The two yearly sheets overlap in December 2010, which would double-count those orders.
    df = df.drop_duplicates()
    df["week"] = pd.to_datetime(df["InvoiceDate"]).dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
    weeks = pd.date_range(df["week"].min(), df["week"].max(), freq="W-MON")[1:-1]  # whole weeks only
    wide = df.pivot_table(index="week", columns="StockCode", values="Quantity", aggfunc="sum").reindex(weeks).fillna(0)
    # Choose products without looking at the test weeks.
    past = wide.iloc[:-TEST_WEEKS]
    regular = past.columns[(past.iloc[-52:] > 0).mean() > 0.8]
    keep = past[regular].iloc[-52:].sum().nlargest(N_PRODUCTS).index
    names = df.groupby("StockCode")["Description"].agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "")
    long = wide[keep].astype(int).rename_axis("week").reset_index().melt("week", var_name="code", value_name="units")
    long["product"] = long["code"].map(names).str.strip().str.capitalize()
    return long


def to_wide(long):
    return long.pivot(index="week", columns="code", values="units").sort_index()


def make_features(wide: pd.DataFrame, origin: int, h: int):
    """Features for predicting week origin+h, using data up to and including week `origin` only.

    Returns (features, level). Sales are divided by `level`, each product's recent average, so that one
    model can learn from fast and slow sellers together.
    """
    V = wide.to_numpy(float)
    past = V[: origin + 1]
    level = past[-8:].mean(0) + 1
    X = {f"lag_{k}": past[-1 - k] / level for k in range(LAGS)}
    X["mean_4_vs_8"] = past[-4:].mean(0) / level
    X["mean_26_vs_8"] = past[-26:].mean(0) / level
    X["volatility"] = past[-8:].std(0) / level
    X["log_level"] = np.log(level)
    X["horizon"] = np.full(V.shape[1], h)
    target_week = wide.index[origin] + pd.Timedelta(weeks=h)
    X["week_of_year"] = np.full(V.shape[1], target_week.isocalendar().week)
    X["last_year_ratio"] = np.full(V.shape[1], np.nan)
    j = origin + h - 52
    if j - h - 7 >= 0:  # how this same step ahead looked one year earlier, across the shop
        now = V[max(0, j - h - 7): j - h + 1].sum() / 8
        X["last_year_ratio"] = np.full(V.shape[1], V[j].sum() / max(now, 1))
    return pd.DataFrame(X, index=wide.columns), level


def training_set(wide, last_known):
    """Every (origin, horizon) pair whose answer is already known at week index `last_known`."""
    Xs, ys, ws = [], [], []
    V = wide.to_numpy(float)
    for o in range(26, last_known):
        for h in range(1, HORIZON + 1):
            if o + h > last_known:
                continue
            f, level = make_features(wide, o, h)
            Xs.append(f), ys.append(V[o + h] / level), ws.append(np.sqrt(level))
    return pd.concat(Xs), np.concatenate(ys), np.concatenate(ws)


def fit(wide, last_known):
    X, y, w = training_set(wide, last_known)
    cap = np.quantile(y, 0.995)  # one-off bulk orders should not drive the model
    y = np.minimum(y, cap)
    kw = dict(learning_rate=0.05, max_iter=150, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0,
              random_state=0)
    return {
        "expected": HistGradientBoostingRegressor(loss="absolute_error", **kw).fit(X, y, w),
        "low": HistGradientBoostingRegressor(loss="quantile", quantile=0.1, **kw).fit(X, y),
        "high": HistGradientBoostingRegressor(loss="quantile", quantile=0.9, **kw).fit(X, y),
    }


def forecast(models, wide, origin=None) -> pd.DataFrame:
    origin = len(wide) - 1 if origin is None else origin
    rows = []
    for h in range(1, HORIZON + 1):
        f, level = make_features(wide, origin, h)
        p = {k: np.maximum(m.predict(f) * level, 0) for k, m in models.items()}
        low, mid, high = np.sort(np.stack([p["low"], p["expected"], p["high"]]), axis=0)
        rows.append(pd.DataFrame({"week": wide.index[origin] + pd.Timedelta(weeks=h), "code": wide.columns,
                                  "horizon": h, "expected": mid, "low": low, "high": high}))
    return pd.concat(rows, ignore_index=True)


def wape(actual, pred):
    """Total error as a share of total sales."""
    return float(np.abs(np.asarray(actual) - np.asarray(pred)).sum() / np.asarray(actual).sum())


def backtest(wide, first_origin, last_origin):
    """Refit and forecast at each origin, exactly as it would run live."""
    V, out = wide.to_numpy(float), []
    for o in range(first_origin, last_origin + 1, HORIZON):
        f = forecast(fit(wide, o), wide, o)
        f["actual"] = np.concatenate([V[o + h] for h in range(1, HORIZON + 1)])
        f["last_4_weeks"] = np.tile(V[o - 3: o + 1].mean(0), HORIZON)
        f["same_week_last_year"] = np.concatenate([V[o + h - 52] for h in range(1, HORIZON + 1)])
        out.append(f)
    return pd.concat(out, ignore_index=True)


def main():
    if (RAW / "onlineretail2.rda").exists():
        build_weekly().to_csv(WEEKLY, index=False)
    wide = to_wide(pd.read_csv(WEEKLY, parse_dates=["week"], dtype={"code": str}))
    n = len(wide)
    bt = backtest(wide, n - 1 - TEST_WEEKS, n - 1 - HORIZON)
    report = {
        "products": wide.shape[1], "weeks": n, "first_week": str(wide.index[0].date()),
        "last_week": str(wide.index[-1].date()), "test_weeks": TEST_WEEKS,
        "test_wape": {"Same week last year": wape(bt.actual, bt.same_week_last_year),
                      "Average of last 4 weeks": wape(bt.actual, bt.last_4_weeks),
                      "Gradient boosting": wape(bt.actual, bt.expected)},
        "bias": {"Gradient boosting": float(bt.expected.sum() / bt.actual.sum() - 1),
                 "Average of last 4 weeks": float(bt.last_4_weeks.sum() / bt.actual.sum() - 1)},
        "share_below_top_of_range": float((bt.actual <= bt.high).mean()),
        "share_inside_range": float(((bt.actual >= bt.low) & (bt.actual <= bt.high)).mean()),
        "by_period": {str(o.date()): {"model": wape(g.actual, g.expected), "last_4": wape(g.actual, g.last_4_weeks)}
                      for o, g in bt.groupby(bt.week - pd.to_timedelta(bt.horizon, unit="W"))},
    }
    joblib.dump(fit(wide, n - 1), MODELS / "sales.joblib", compress=3)
    bt.to_csv(PROCESSED / "sales_backtest.csv", index=False, float_format="%.1f")
    (REPORTS / "sales.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
