from datetime import date, timedelta

import plotly.graph_objects as go
import streamlit as st

from app_pages.common import base_layout, colors, hbar, load_model, load_report, show
from ml.no_show import make_features

report, model = load_report("no_show"), load_model("no_show")
cut = report["risk_cutoffs"]

st.title("Will this patient miss the appointment?")
left, right = st.columns([1, 1], gap="large")
with left:
    c1, c2 = st.columns(2)
    booked = c1.date_input("Booked on", date.today())
    visit = c2.date_input("Appointment date", max(date.today(), booked) + timedelta(days=14), min_value=booked)
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", 0, 115, 30)
    sex = c2.selectbox("Sex", ["Female", "Male"])
    c1, c2 = st.columns(2)
    past = c1.number_input("Earlier appointments", 0, 100, 0)
    missed = c2.number_input("Of those, missed", 0, 100, 0)
    c1, c2 = st.columns(2)
    hyper = c1.checkbox("Has hypertension")
    diab = c2.checkbox("Has diabetes")

with right:
    if missed > past:
        st.error("Missed appointments cannot be more than earlier appointments.")
        st.stop()
    lead = (visit - booked).days
    X = make_features(lead, age, sex == "Female", hyper, diab, visit.weekday(), past, missed)
    p = float(model.predict_proba(X)[0, 1])
    st.metric("Chance of a no-show", f"{p:.0%}",
              help=f"The average in the test weeks was {report['test_no_show_rate']:.0%}.")
    if p >= cut["high"]:
        st.error("**High risk.** Phone the patient to confirm, and offer a sooner date if there is one.",
                 icon=":material/call:")
    elif p >= cut["medium"]:
        st.warning("**Medium risk.** Send a reminder message the day before.", icon=":material/sms:")
    else:
        st.success("**Low risk.** No extra step needed.", icon=":material/check_circle:")
    st.caption(f"Booked {lead} day{'s' * (lead != 1)} ahead. High risk means among the top 20% of recent bookings.")
    if lead > 60 or visit.weekday() == 6:
        st.info("The training data has few bookings like this one, so treat the result with extra care.")

st.divider()
st.header("How good is it?")
t, later = report["test"], report["test_excluding_same_day"]
c1, c2, c3 = st.columns(3)
c1.metric("ROC AUC, all bookings", f"{t['roc_auc']:.2f}", help="0.5 is guessing, 1.0 is perfect.")
c2.metric("ROC AUC, without same-day bookings", f"{later['roc_auc']:.2f}")
c3.metric("Missed visits caught in the top 20%", f"{t['recall_top20']:.0%}")
st.write("Much of the score comes from one easy pattern: people who book for the same day almost always turn up. "
         "For bookings made ahead, no-shows are hard to predict from this data, and the model is only somewhat "
         "better than guessing.")

a, b = st.columns(2, gap="large")
with a:
    st.subheader("Do the percentages mean what they say?")
    col, c = colors(), report["calibration"]
    fig = go.Figure()
    fig.add_scatter(x=[0, .45], y=[0, .45], mode="lines", line=dict(color=col["muted"], dash="dot", width=1),
                    name="Perfect match", hoverinfo="skip")
    fig.add_scatter(x=[r["p"] for r in c], y=[r["y"] for r in c], mode="lines+markers", name="Model",
                    line=dict(color=col["blue"], width=2), marker=dict(size=9),
                    hovertemplate="Predicted %{x:.0%}, actual %{y:.0%}<extra></extra>")
    base_layout(fig, 340)
    fig.update_xaxes(title="Predicted chance", tickformat=".0%")
    fig.update_yaxes(title="Actually missed", tickformat=".0%")
    show(fig, "calibration")
    st.caption("Close to the line, but slightly too high: no-shows were less common in the test weeks.")
with b:
    st.subheader("Models compared")
    v = report["validation"]
    show(hbar(list(v), [m["roc_auc"] for m in v.values()], ".3f", 260), "compare")
    st.caption(f"ROC AUC on validation weeks. {report['chosen']} had the best precision-recall score and was chosen.")
