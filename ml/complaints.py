"""Complaint routing model: reads a customer's complaint and picks the right department.

Run with:  python -m ml.complaints
"""
import json
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import ComplementNB

from ml.paths import MODELS, RAW, REPORTS

# Eleven product labels become seven departments. Tiny, overlapping products are merged.
DEPARTMENTS = {
    "Debt collection": "Debt collection", "Mortgage": "Mortgages", "Credit reporting": "Credit reporting",
    "Credit card": "Cards", "Prepaid card": "Cards",
    "Bank account or service": "Bank accounts & transfers", "Money transfers": "Bank accounts & transfers",
    "Consumer Loan": "Consumer loans", "Payday loan": "Consumer loans", "Student loan": "Student loans",
}


def clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"x{2,}", " ", text)  # the regulator masks private details as XXXX
    text = re.sub(r"[^a-z' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_raw(path=RAW / "complaints.csv"):
    df = pd.read_csv(path, usecols=["date_received", "product", "consumer_complaint_narrative"], low_memory=False)
    df = df.dropna(subset=["consumer_complaint_narrative"])
    df["department"] = df["product"].map(DEPARTMENTS)
    df = df.dropna(subset=["department"])
    df["text"] = df["consumer_complaint_narrative"].map(clean)
    df = df[df["text"].str.len() > 20]
    # Copy-pasted letters would otherwise appear in both training and test data.
    df = df.drop_duplicates("text")
    df["date"] = pd.to_datetime(df["date_received"], format="%m/%d/%Y")
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def candidates():
    return {
        "Baseline (largest department)": DummyClassifier(strategy="most_frequent"),
        "Naive Bayes": ComplementNB(),
        "Logistic regression": LogisticRegression(C=3, max_iter=1000),
        "Logistic regression (balanced)": LogisticRegression(C=3, max_iter=1000, class_weight="balanced"),
    }


def route(bundle, text, top_words=6):
    """Return (probabilities by department, words that pushed towards the winner)."""
    X = bundle["vectorizer"].transform([clean(text)])
    model = bundle["model"]
    p = pd.Series(model.predict_proba(X)[0], index=model.classes_).sort_values(ascending=False)
    row = model.coef_[list(model.classes_).index(p.index[0])]
    pushes = pd.Series(X.data * row[X.indices], index=bundle["vectorizer"].get_feature_names_out()[X.indices])
    return p, pushes[pushes > 0].nlargest(top_words)


def main():
    df = load_raw()
    n = len(df)
    train, val, test = df[: int(n * .7)], df[int(n * .7): int(n * .85)], df[int(n * .85):]

    def vectorizer():
        return TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=40000, sublinear_tf=True,
                               stop_words="english", dtype=np.float32)

    vec = vectorizer()
    Xtr, Xv = vec.fit_transform(train["text"]), vec.transform(val["text"])
    results = {}
    for name, model in candidates().items():
        pred = model.fit(Xtr, train["department"]).predict(Xv)
        results[name] = {"accuracy": accuracy_score(val["department"], pred),
                         "macro_f1": f1_score(val["department"], pred, average="macro")}
    best = max(results, key=lambda k: results[k]["macro_f1"])

    both = pd.concat([train, val])
    vec = vectorizer()
    model = candidates()[best].fit(vec.fit_transform(both["text"]), both["department"])
    P = model.predict_proba(vec.transform(test["text"]))
    pred, y = model.classes_[P.argmax(1)], test["department"].to_numpy()
    conf = P.max(1)
    review = [{"threshold": t, "auto_routed": float((conf >= t).mean()),
               "accuracy_when_routed": float((pred == y)[conf >= t].mean())} for t in (0, .4, .5, .6, .7, .8, .9)]
    labels = list(model.classes_)
    report = {
        "rows": n, "train_rows": len(both), "test_rows": len(test),
        "test_from": str(test["date"].min().date()), "test_to": str(test["date"].max().date()),
        "validation": results, "chosen": best,
        "test": {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
                 "baseline_accuracy": float((y == both["department"].mode()[0]).mean())},
        "per_department_f1": dict(zip(labels, f1_score(y, pred, average=None, labels=labels).round(3))),
        "human_review": review,
        "confusion": {"labels": labels, "matrix": confusion_matrix(y, pred, labels=labels).tolist()},
    }
    vec.stop_words_ = None
    model.coef_ = model.coef_.astype(np.float32)
    joblib.dump({"vectorizer": vec, "model": model}, MODELS / "complaints.joblib", compress=3)
    (REPORTS / "complaints.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
