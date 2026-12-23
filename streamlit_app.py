import streamlit as st

st.set_page_config(page_title="Business Prediction Suite", page_icon=":material/insights:", layout="wide")

st.navigation([
    st.Page("app_pages/home.py", title="Overview", icon=":material/home:", default=True),
    st.Page("app_pages/no_show.py", title="Appointment no-shows", icon=":material/event_busy:"),
    st.Page("app_pages/complaints.py", title="Complaint routing", icon=":material/alt_route:"),
    st.Page("app_pages/sales.py", title="Sales forecast", icon=":material/trending_up:"),
]).run()
