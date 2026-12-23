import pandas as pd
import streamlit as st

from app_pages.common import hbar, load_model, load_report, show
from ml.complaints import clean, route

report, bundle = load_report("complaints"), load_model("complaints")

EXAMPLES = {
    "Mortgage": "My mortgage servicer lost my last payment and now they are threatening foreclosure on my home.",
    "Unknown debt": "A collection agency keeps calling me at work about a debt I never owed. I asked for proof "
                    "and they sent nothing.",
    "Card fraud": "Someone used my credit card for purchases I did not make and the bank refuses to refund me.",
    "Unclear": "I am very unhappy with your service and nobody answers my emails.",
}

st.title("Which department should handle this?")
left, right = st.columns([1, 1], gap="large")
with left:
    pick = st.pills("Try an example", list(EXAMPLES), default="Mortgage")
    text = st.text_area("Complaint", EXAMPLES.get(pick, ""), height=180, max_chars=5000)
    threshold = st.slider("Send to a person when confidence is below", 0.4, 0.9, 0.7, 0.1, format="percent")

with right:
    known = bundle["vectorizer"].transform([clean(text)]).nnz
    if known < 3:
        st.info("Write a sentence or two in English. There are not enough words here to judge.")
    else:
        p, words = route(bundle, text)
        sure = "over 99%" if p.iloc[0] > 0.99 else f"{p.iloc[0]:.0%}"
        if p.iloc[0] >= threshold:
            st.success(f"**Send to {p.index[0]}** ({sure} confident)", icon=":material/check_circle:")
        else:
            st.warning(f"**Needs a person.** Best guess is {p.index[0]}, at only {p.iloc[0]:.0%}.",
                       icon=":material/person_search:")
        show(hbar(list(p.index), list(p.values), ".0%", 290), "probs")
        if len(words):
            st.write("Words that pointed this way: " + ", ".join(f"**{w}**" for w in words.index))

st.divider()
st.header("How good is it?")
r = next(x for x in report["human_review"] if abs(x["threshold"] - threshold) < 0.01)
c1, c2, c3 = st.columns(3)
c1.metric("Accuracy, every complaint", f"{report['test']['accuracy']:.0%}")
c2.metric("Routed without a person", f"{r['auto_routed']:.0%}", help="Changes with the slider above.")
c3.metric("Accuracy on those", f"{r['accuracy_when_routed']:.0%}", help="Changes with the slider above.")
st.write(f"Tested on {report['test_rows']:,} complaints received after the training period. Always guessing the "
         f"largest department would score {report['test']['baseline_accuracy']:.0%}.")

a, b = st.columns(2, gap="large")
with a:
    st.subheader("Score by department")
    f1 = pd.Series(report["per_department_f1"]).sort_values(ascending=False)
    show(hbar(list(f1.index), list(f1.values), ".2f", 300), "f1")
    st.caption("F1 score. Consumer loans is weakest because its complaints often read like debt collection ones.")
with b:
    st.subheader("Where the mistakes go")
    m = pd.DataFrame(report["confusion"]["matrix"], report["confusion"]["labels"], report["confusion"]["labels"])
    s = m.stack()
    s = s[s.index.get_level_values(0) != s.index.get_level_values(1)].nlargest(6)
    st.dataframe(pd.DataFrame({"Correct department": s.index.get_level_values(0),
                               "Sent to instead": s.index.get_level_values(1), "Complaints": s.values}),
                 hide_index=True, width="stretch")
