import streamlit as st

from app_pages.common import load_report

ns, co, sa = load_report("no_show"), load_report("complaints"), load_report("sales")

st.title("Business Prediction Suite")
st.write("Three machine learning models for everyday business decisions, each trained on real public data "
         "and tested on dates later than the ones it learned from.")

a, b, c = st.columns(3)
with a.container(border=True):
    st.subheader("No-shows")
    st.metric("Missed visits caught", f"{ns['test']['recall_top20']:.0%}",
              help="When only the riskiest 20% of bookings are phoned. Phoning a random 20% would catch about 20%.")
    st.write(f"Trained on {ns['train_rows']:,} clinic bookings from Brazil.")
    st.page_link("app_pages/no_show.py", label="Score a booking", icon=":material/arrow_forward:")
with b.container(border=True):
    st.subheader("Complaint routing")
    st.metric("Sent to the right department", f"{co['test']['accuracy']:.0%}",
              help=f"Always guessing the largest department scores {co['test']['baseline_accuracy']:.0%}.")
    st.write(f"Trained on {co['train_rows']:,} complaints to a US regulator.")
    st.page_link("app_pages/complaints.py", label="Route a complaint", icon=":material/arrow_forward:")
with c.container(border=True):
    st.subheader("Sales forecast")
    w = sa["test_wape"]
    st.metric("Less error than a 4-week average", f"{1 - w['Gradient boosting'] / w['Average of last 4 weeks']:.0%}",
              help="Measured over 12 weeks the model had not seen.")
    st.write(f"Built on {sa['weeks']} weeks of sales for {sa['products']} products from a UK online shop.")
    st.page_link("app_pages/sales.py", label="See a forecast", icon=":material/arrow_forward:")

st.caption("This is a demonstration on public data from three unrelated organisations. "
           "It is not a live business system, and the no-show model is not medical advice.")
