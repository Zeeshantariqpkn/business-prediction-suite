"""Appointment no-show model: features, training and evaluation.

Run with:  python -m ml.no_show
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.paths import MODELS, RAW, REPORTS

NUMERIC = ["lead_days", "age", "past_visits", "past_no_shows", "past_no_show_rate"]
FLAGS = ["is_female", "hypertension", "diabetes", "same_day"]
FEATURES = NUMERIC + FLAGS + ["weekday"]
# Left out on purpose:
#   SMS_received          - the clinic decides this after booking, and it is the action we want to choose
#   Scholarship, Neighbourhood - stand-ins for poverty; people should not be ranked by them
#   Alcoholism, Handcap   - sensitive health details that a booking form should not need


def load_raw(path=RAW / "no_show.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["scheduled"] = pd.to_datetime(df["ScheduledDay"]).dt.tz_localize(None).dt.normalize()
    df["appointment"] = pd.to_datetime(df["AppointmentDay"]).dt.tz_localize(None).dt.normalize()
    df["lead_days"] = (df["appointment"] - df["scheduled"]).dt.days
    # A visit cannot be booked after it happened, and an age cannot be negative.
    df = df[(df["lead_days"] >= 0) & (df["Age"] >= 0)].copy()
    df["no_show"] = (df["No-show"] == "Yes").astype(int)
    return df.reset_index(drop=True)


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Count each patient's earlier visits, using only visits that were over before the booking was made."""
    visits = np.zeros(len(df), dtype=int)
    misses = np.zeros(len(df), dtype=int)
    for idx in df.groupby("PatientId").indices.values():
        if len(idx) < 2:
            continue
        appt = df["appointment"].to_numpy()[idx]
        booked = df["scheduled"].to_numpy()[idx]
        missed = df["no_show"].to_numpy()[idx]
        earlier = appt[None, :] < booked[:, None]
        visits[idx] = earlier.sum(axis=1)
        misses[idx] = (earlier * missed[None, :]).sum(axis=1)
    out = df.copy()
    out["past_visits"] = visits
    out["past_no_shows"] = misses
    return out


def make_features(lead_days, age, is_female, hypertension, diabetes, weekday, past_visits, past_no_shows):
    """Build the model input. Accepts single values (the app) or columns (training)."""
    X = pd.DataFrame({
        "lead_days": np.atleast_1d(lead_days), "age": np.atleast_1d(age),
        "is_female": np.atleast_1d(is_female), "hypertension": np.atleast_1d(hypertension),
        "diabetes": np.atleast_1d(diabetes), "weekday": np.atleast_1d(weekday),
        "past_visits": np.atleast_1d(past_visits), "past_no_shows": np.atleast_1d(past_no_shows),
    })
    X["same_day"] = (X["lead_days"] == 0).astype(int)
    # Smoothed towards the 20% average, so one missed visit does not read as "always misses".
    X["past_no_show_rate"] = (X["past_no_shows"] + 0.2 * 3) / (X["past_visits"] + 3)
    return X[FEATURES].astype(float)


def features_from_raw(df):
    return make_features(df["lead_days"], df["Age"], df["Gender"] == "F", df["Hipertension"], df["Diabetes"],
                         df["appointment"].dt.weekday, df["past_visits"], df["past_no_shows"])


def split(df):
    """Split by time: learn from the past, test on the future."""
    train = df["appointment"] < "2016-05-24"
    test = df["appointment"] >= "2016-06-01"
    return train, ~train & ~test, test


def candidates():
    scaled = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC), ("flags", "passthrough", FLAGS),
        ("day", OneHotEncoder(handle_unknown="ignore"), ["weekday"])])
    return {
        "Baseline (average rate)": DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(scaled, LogisticRegression(max_iter=2000)),
        "Random forest": RandomForestClassifier(300, min_samples_leaf=40, n_jobs=-1, random_state=0),
        "Gradient boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                                            min_samples_leaf=100, random_state=0),
    }


def score(y, p):
    top = np.argsort(-p, kind="stable")[: int(len(p) * 0.2)]
    y = np.asarray(y)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "precision_top20": y[top].mean(), "recall_top20": y[top].sum() / y.sum()}


def main():
    df = add_history(load_raw())
    X, y = features_from_raw(df), df["no_show"]
    train, val, test = split(df)
    results, fitted = {}, {}
    for name, model in candidates().items():
        model.fit(X[train], y[train])
        fitted[name] = model
        results[name] = score(y[val], model.predict_proba(X[val])[:, 1])
    best = max(results, key=lambda n: results[n]["pr_auc"])

    # The winner is refitted on train + validation, then scored once on the untouched test weeks.
    final = candidates()[best].fit(X[train | val], y[train | val])
    p = final.predict_proba(X[test])[:, 1]
    later = (df.loc[test, "lead_days"] > 0).to_numpy()
    yt = y[test].to_numpy()
    bins = pd.qcut(p, 10, duplicates="drop")
    calibration = pd.DataFrame({"p": p, "y": yt}).groupby(bins, observed=True).mean()
    report = {
        "rows": int(len(df)), "train_rows": int((train | val).sum()), "test_rows": int(test.sum()),
        "test_no_show_rate": float(yt.mean()), "validation": results, "chosen": best,
        "test": score(yt, p), "test_excluding_same_day": score(yt[later], p[later]),
        "calibration": calibration.round(4).to_dict("records"),
        "risk_cutoffs": {"medium": float(np.quantile(p, 0.5)), "high": float(np.quantile(p, 0.8))},
    }
    later_all = df[df["lead_days"] > 2]
    report["sms_puzzle"] = {
        "all": df.groupby("SMS_received")["no_show"].mean().to_dict(),
        "booked_3_plus_days_ahead": later_all.groupby("SMS_received")["no_show"].mean().to_dict()}
    joblib.dump(final, MODELS / "no_show.joblib", compress=3)
    (REPORTS / "no_show.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
