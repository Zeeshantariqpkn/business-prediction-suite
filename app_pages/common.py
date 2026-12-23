import json

import joblib
import plotly.graph_objects as go
import streamlit as st

from ml.paths import MODELS, REPORTS


@st.cache_resource
def load_model(name):
    return joblib.load(MODELS / f"{name}.joblib")


@st.cache_data
def load_report(name):
    return json.loads((REPORTS / f"{name}.json").read_text())


def colors():
    dark = st.context.theme.type == "dark"
    return {"blue": "#338ced" if dark else "#257de0", "orange": "#e76624" if dark else "#f47230",
            "band": "rgba(51,140,237,0.18)", "grid": "#383838" if dark else "#e6e6e6",
            "muted": "#9c9c9c" if dark else "#666666"}


def base_layout(fig, height=360, **kw):
    c = colors()
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=36, b=8), hovermode=kw.pop("hovermode", "closest"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), bargap=0.35, **kw)
    fig.update_xaxes(gridcolor=c["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=c["grid"], zeroline=False)
    return fig


def hbar(labels, values, fmt=".0%", height=300):
    """Horizontal bars, largest at the top, with the value written beside each bar."""
    c = colors()
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker=dict(color=c["blue"], cornerradius=4),
                           text=[format(v, fmt) for v in values], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:" + fmt + "}<extra></extra>"))
    base_layout(fig, height)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(visible=False, range=[0, max(values) * 1.18])
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})
