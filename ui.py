import html

import altair as alt
import pandas as pd
import streamlit as st

RISK = {
    "Critical (P1)": ("#B42318", "🔴"),
    "High (P2)": ("#B54708", "🟠"),
    "Elevated (P3)": ("#7A5D00", "🟡"),
    "Nominal": ("#067647", "🟢"),
}

CSS = (
    "<style>"
    ".kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:4px 0 16px}"
    ".kpi,.st-key-detail{background:linear-gradient(135deg,rgba(99,102,241,.14),rgba(20,184,166,.07));"
    "border:1px solid rgba(128,128,160,.25);border-radius:16px;backdrop-filter:blur(12px)}"
    ".kpi{padding:16px 18px;animation:rise .45s ease-out both}"
    ".kpi small{opacity:.75}"
    ".kpi b{display:block;font-size:1.7rem;font-variant-numeric:tabular-nums}"
    ".st-key-detail{padding:16px}"
    ".pill{display:inline-block;padding:3px 12px;border-radius:99px;color:#fff;font-weight:600}"
    "@keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}"
    "@media (prefers-reduced-motion:reduce){.kpi{animation:none}}"
    "</style>"
)


def kpis(items: list[tuple[str, str]]) -> None:
    cards = "".join(
        f'<div class="kpi"><small>{html.escape(k)}</small><b>{html.escape(v)}</b></div>'
        for k, v in items
    )
    st.markdown(f'<div class="kpis">{cards}</div>', unsafe_allow_html=True)


def badge(level: str, probability: float) -> None:
    color, icon = RISK.get(level, RISK["Nominal"])
    clamped = min(max(float(probability), 0.0), 1.0)
    st.markdown(
        f'<span class="pill" style="background:{color}">{icon} {html.escape(level)}</span>',
        unsafe_allow_html=True,
    )
    st.progress(clamped, text=f"Fraud probability {clamped:.1%}")


def severity_chart(levels: pd.Series) -> None:
    data = (
        levels.value_counts()
        .reindex(list(RISK), fill_value=0)
        .rename_axis("Risk")
        .reset_index(name="Transactions")
    )
    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadius=6)
        .encode(
            x=alt.X("Risk:N", sort=list(RISK), title=None),
            y="Transactions:Q",
            color=alt.Color(
                "Risk:N",
                scale=alt.Scale(domain=list(RISK), range=[c for c, _ in RISK.values()]),
                legend=None,
            ),
            tooltip=["Risk", "Transactions"],
        )
    )
    st.altair_chart(chart, use_container_width=True)


def score_chart(probabilities: pd.Series, threshold: float) -> None:
    bars = (
        alt.Chart(pd.DataFrame({"p": probabilities}))
        .mark_bar()
        .encode(
            x=alt.X("p:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title="Fraud probability"),
            y=alt.Y("count()", title="Transactions"),
            tooltip=[alt.Tooltip("count()", title="Transactions")],
        )
    )
    line = (
        alt.Chart(pd.DataFrame({"t": [threshold]}))
        .mark_rule(color="#E5484D", strokeDash=[6, 4])
        .encode(x="t:Q")
    )
    st.altair_chart(bars + line, use_container_width=True)


def rank_chart(data: pd.DataFrame, name: str, value: str, title: str) -> None:
    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadius=4)
        .encode(
            x=alt.X(f"{value}:Q", title=title),
            y=alt.Y(f"{name}:N", sort="-x", title=None),
            tooltip=[name, value],
        )
    )
    st.altair_chart(chart, use_container_width=True)
