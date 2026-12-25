import hashlib

import pandas as pd
import streamlit as st

import ui
from core import (
    ACTIONABLE,
    MODEL,
    SAMPLE,
    build_preset,
    compute_drift_report,
    find_amount_column,
    label,
    load_bundle,
    load_csv,
    load_decisions,
    predict_probabilities as predict,
    save_decision,
    score,
)

GROUPS = {
    "Payment": ["amount", "merchant", "channel", "auth", "cvv", "card_type"],
    "Customer": ["customer", "account", "card_age", "disputes"],
    "Device": ["device", "vpn", "ip_", "distance", "foreign", "billing"],
}
INTS = {
    "txn_count_last_24h": (0, 1000),
    "card_age_months": (0, 1200),
    "customer_age": (18, 120),
    "cvv_retry_count": (0, 20),
    "time_of_day_hour": (0, 23),
    "day_of_week": (0, 6),
    "prior_disputes": (0, 100),
}


@st.cache_resource
def cached_bundle(version: float) -> dict:
    return load_bundle(MODEL)


@st.cache_data(show_spinner="Scoring transactions")
def cached_score(df: pd.DataFrame, threshold: float, cutoff: float, version: float, _bundle: dict) -> pd.DataFrame:
    return score(df, _bundle, predict, threshold, cutoff)


def queue_key(ids: pd.Series) -> str:
    digest = hashlib.md5("|".join(ids.astype(str)).encode("utf-8")).hexdigest()[:12]
    return f"queue-{digest}"


def queue(scored: pd.DataFrame) -> None:
    saved = load_decisions()
    view = scored.assign(status=scored.transaction_id.map(saved).fillna("Pending"))

    a, b, c = st.columns(3)
    sev = a.multiselect(
        "Severity",
        ["Critical (P1)", "High (P2)", "Elevated (P3)", "Nominal"],
        ["Critical (P1)", "High (P2)", "Elevated (P3)"],
    )
    status = b.selectbox("Status", ["Pending", "All", "Confirmed fraud", "False positive", "Escalated"])
    text = c.text_input("Search reason or driver")

    view = view[view.alert_severity.isin(sev)]
    if status != "All":
        view = view[view.status == status]
    if text:
        view = view[(view.reason_codes + " " + view.top_drivers).str.contains(text, case=False, regex=False)]
    view = view.sort_values("priority_score", ascending=False)

    ui.kpis([
        ("In view", f"{len(view):,}"),
        ("Critical", f"{(view.alert_severity == 'Critical (P1)').sum():,}"),
        ("Total amount", f"${view.exposure_amount.sum():,.2f}"),
    ])

    if view.empty:
        st.info("No transactions match. Change the filters.")
        return

    left, right = st.columns([3, 2])
    event = left.dataframe(
        view[["alert_severity", "fraud_probability", "exposure_amount", "transaction_id", "status"]].assign(
            alert_severity=view.alert_severity.map(lambda v: f"{ui.RISK[v][1]} {v}")
        ),
        hide_index=True,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row",
        key=queue_key(view.transaction_id),
        column_config={
            "alert_severity": "Risk",
            "exposure_amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            "fraud_probability": st.column_config.NumberColumn("Probability", format="percent"),
            "transaction_id": "Transaction",
            "status": "Status",
        },
    )
    left.download_button(
        "Export filtered queue CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="fraud_review_queue.csv",
        mime="text/csv",
    )

    rows = event.selection.rows
    row = view.iloc[rows[0] if rows else 0]
    with right.container(key="detail"):
        st.subheader(f"Transaction {row.transaction_id}")
        ui.badge(row.alert_severity, row.fraud_probability)
        st.write(row.recommended_action)
        st.write("Reasons:", row.reason_codes.replace("_", " ").lower())
        st.write("Top drivers:", row.top_drivers)
        for name in ["Confirmed fraud", "False positive", "Escalated"]:
            if st.button(name, key=name, use_container_width=True):
                save_decision(row.transaction_id, name)
                st.rerun()
        with st.expander("Transaction details"):
            st.dataframe(
                pd.DataFrame({"Value": {label(k): str(row[k]) for k in st.session_state.cols}}),
                use_container_width=True,
            )


def apply_preset(bundle: dict, mode: str) -> None:
    for col, value in build_preset(bundle, mode).items():
        if col in bundle["num_cols"]:
            value = int(round(value)) if col in INTS else float(value)
        elif col in bundle["bool_cols"]:
            value = bool(value)
        st.session_state[f"sim_{col}"] = value


def simulator(bundle: dict, threshold: float, cutoff: float) -> None:
    cols = bundle["raw_cols"]
    if "sim_values" not in st.session_state:
        st.session_state.sim_values = {}
        apply_preset(bundle, "normal")
    else:  # restore fields after visiting another page
        for k, v in st.session_state.sim_values.items():
            st.session_state.setdefault(k, v)

    for slot, (name, mode) in zip(
        st.columns(3),
        [("Typical", "normal"), ("High amount", "high_amount"), ("Unusual", "unusual_pattern")],
    ):
        slot.button(name, on_click=apply_preset, args=(bundle, mode))

    group = {c: next((g for g, keys in GROUPS.items() if any(k in c for k in keys)), "History") for c in cols}
    row = {}
    for tab, name in zip(st.tabs([*GROUPS, "History"]), [*GROUPS, "History"]):
        for c in [c for c in cols if group[c] == name]:
            key = f"sim_{c}"
            if c in bundle["bool_cols"]:
                row[c] = float(tab.checkbox(label(c), key=key))
            elif c in bundle["cat_cols"]:
                row[c] = tab.selectbox(label(c), bundle["cat_options"][c], key=key)
            elif c in INTS:
                lo, hi = INTS[c]
                st.session_state[key] = min(max(int(round(float(st.session_state[key]))), lo), hi)
                row[c] = tab.number_input(label(c), lo, hi, step=1, key=key)
            else:
                row[c] = tab.number_input(label(c), min_value=0.0, key=key)

    st.session_state.sim_values = {f"sim_{c}": st.session_state[f"sim_{c}"] for c in cols}
    inputs = (row, threshold, cutoff)
    if st.button("Score transaction", type="primary"):
        df = pd.DataFrame([row])
        result = score(df, bundle, predict, threshold, cutoff).iloc[0]
        tips = []
        for c, tip in ACTIONABLE.items():
            if c not in bundle["baseline_row"]:
                continue
            changed = df.assign(**{c: bundle["baseline_row"][c]})
            p = float(predict(changed[cols], bundle)[0])
            if p < threshold <= result.fraud_probability:
                tips.append(f"{tip}. With the typical value, the score would be {p:.1%}.")
        st.session_state.result = (inputs, result, tips)

    if "result" in st.session_state:
        used, result, tips = st.session_state.result
        if used != inputs:
            st.warning("Inputs changed. Score again to update this result.")
        ui.badge(result.alert_severity, result.fraud_probability)
        st.write(result.recommended_action)
        st.write("Top drivers:", result.top_drivers)
        for tip in tips:
            st.info(tip)


def main() -> None:
    st.set_page_config(page_title="Fraud review", layout="wide")
    if not MODEL.exists():
        st.error("No model found. Run `python train.py` first.")
        return

    model_version = MODEL.stat().st_mtime
    bundle = cached_bundle(model_version)
    st.session_state.cols = bundle["raw_cols"]
    best = min(max(float(bundle["threshold"]), 0.05), 0.95)
    st.session_state.setdefault("threshold_slider", best)
    st.markdown(ui.CSS, unsafe_allow_html=True)

    side = st.sidebar
    side.title("🛡️ Fraud review")
    icons = {"Alert queue": "🚨", "Overview": "📊", "Simulator": "🧪", "Drift": "📈", "Model info": "🧠"}
    page = side.radio("Navigation", list(icons), format_func=lambda p: f"{icons[p]} {p}")
    side.subheader("Data")
    upload = side.file_uploader("Transaction CSV", type="csv")
    side.subheader("Decision settings")
    threshold = side.slider("Probability threshold", 0.05, 0.95, step=0.01, key="threshold_slider")
    side.button("Reset to optimal", on_click=lambda: st.session_state.update(threshold_slider=best))

    amount = find_amount_column(bundle["raw_cols"])
    default_cutoff = (
        max(100.0, float(round(bundle["num_defaults"][amount]["q95"])))
        if amount and amount in bundle["num_defaults"]
        else 500.0
    )
    cutoff = side.number_input("High-value cutoff (USD)", 50.0, value=default_cutoff, step=50.0)
    side.caption("Light or dark mode: menu (⋮) → Settings → Theme.")
    st.title(page)

    if page == "Simulator":
        simulator(bundle, threshold, cutoff)
        return
    if page == "Model info":
        st.write("Model:", bundle["selected_model_name"])
        st.dataframe(pd.DataFrame(bundle["comparison"]).T, use_container_width=True)
        imp = pd.Series(bundle["global_raw_importance"]).rename(index=label).nlargest(10)
        ui.rank_chart(imp.rename_axis("Feature").reset_index(name="Importance"), "Feature", "Importance", "Importance")
        if bundle.get("selected_model_type") == "supervised_mlp":
            st.caption("Permutation importance is skipped for the MLP baseline; all features show equal placeholder weight.")
        return

    source = upload or (SAMPLE if SAMPLE.exists() else None)
    if source is None:
        st.info("Upload a transaction CSV in the sidebar.")
        return
    if upload:
        upload.seek(0)
    try:
        df = load_csv(source, bundle)
    except ValueError as error:
        st.error(str(error))
        return

    scored = cached_score(df, threshold, cutoff, model_version, bundle)
    if page == "Alert queue":
        queue(scored)
    elif page == "Overview":
        flagged = scored[scored.fraud_probability >= threshold]
        cards = [
            ("Transactions", f"{len(scored):,}"),
            ("Fraud alerts", f"{len(flagged):,}"),
            ("Flagged amount", f"${flagged.exposure_amount.sum():,.2f}"),
        ]
        target = bundle["target_col"]
        if target in df and df[target].notna().any():
            known = df[target].notna()
            truth, pred = df.loc[known, target] == 1, scored.loc[known, "fraud_probability"] >= threshold
            hit = (truth & pred).sum()
            cards += [
                ("Precision", f"{hit / max(pred.sum(), 1):.1%}"),
                ("Recall", f"{hit / max(truth.sum(), 1):.1%}"),
            ]
        ui.kpis(cards)
        left, right = st.columns(2)
        with left:
            st.subheader("Alerts by risk level")
            ui.severity_chart(scored.alert_severity)
        with right:
            st.subheader("Score distribution")
            ui.score_chart(scored.fraud_probability, threshold)
    else:
        report = compute_drift_report(df, scored.fraud_probability.to_numpy(), bundle)
        st.info(report["overall_status"])
        ui.kpis([
            ("Score PSI", f"{report['score_psi']:.3f}"),
            ("Drifted features", str(report["drifted_features"])),
        ])
        ui.rank_chart(report["feature_table"].head(10), "feature", "psi", "PSI")
        st.dataframe(report["feature_table"], hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
