from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "fraud_supervised_2026.joblib"
SAMPLE = ROOT / "sample_transactions_2026.csv"
DECISIONS = ROOT / "analyst_decisions.csv"


# ---------------------------------------------------------------------------
# Model & Inference
# ---------------------------------------------------------------------------
class SupervisedFraudMLP(nn.Module):
    """Class-weighted supervised neural network for tabular fraud classification."""

    def __init__(self, input_dim: int):
        super().__init__()
        hidden_1 = max(64, min(128, input_dim * 2))
        hidden_2 = max(32, hidden_1 // 2)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_1),
            nn.BatchNorm1d(hidden_1),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_1, hidden_2),
            nn.BatchNorm1d(hidden_2),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def load_bundle(model_path: Path = MODEL) -> dict:
    bundle = joblib.load(model_path)
    mlp = SupervisedFraudMLP(bundle["input_dim"])
    mlp.load_state_dict(bundle["mlp_state_dict"])
    mlp.eval()
    bundle["mlp_model"] = mlp
    return bundle


def predict_probabilities(df_features: pd.DataFrame, bundle: dict) -> np.ndarray:
    preprocessor = bundle["preprocessor"]
    X_proc = preprocessor.transform(df_features).astype(np.float32)
    m_type = bundle["selected_model_type"]

    if m_type == "ensemble_hgb_rf":
        p_hgb = bundle["hgb_model"].predict_proba(X_proc)[:, 1]
        p_rf = bundle["rf_model"].predict_proba(X_proc)[:, 1]
        return 0.65 * p_hgb + 0.35 * p_rf
    if m_type == "hist_gradient_boosting":
        return bundle["hgb_model"].predict_proba(X_proc)[:, 1]
    if m_type == "random_forest":
        return bundle["rf_model"].predict_proba(X_proc)[:, 1]

    with torch.no_grad():
        x_t = torch.from_numpy(X_proc)
        return torch.sigmoid(bundle["mlp_model"](x_t)).numpy()


# ---------------------------------------------------------------------------
# CSV Validation
# ---------------------------------------------------------------------------
BOOLS = {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0, "yes": 1, "no": 0}


def load_csv(source, bundle: dict) -> pd.DataFrame:
    """Return a clean frame, or raise ValueError saying how to fix the file."""
    try:
        df = pd.read_csv(source)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        raise ValueError(
            "The file can't be read. Upload a comma-separated UTF-8 file with a header row."
        )
    if df.empty:
        raise ValueError("The file has no rows. Add at least one transaction.")
    missing = [c for c in bundle["raw_cols"] if c not in df.columns]
    if missing:
        raise ValueError(f"Add these missing columns: {', '.join(missing)}")

    target = bundle["target_col"]
    numeric = bundle["num_cols"] + bundle["bool_cols"] + ([target] if target in df else [])
    for col in numeric:
        raw = df[col]
        if col in bundle["num_cols"]:
            new = pd.to_numeric(raw, errors="coerce")
        else:
            new = raw.astype(str).str.strip().str.lower().map(BOOLS)
        bad = new.isna() & raw.notna()
        if bad.any():
            raise ValueError(
                f"Column {col} has an invalid value on file line {int(bad.to_numpy().argmax()) + 2}."
            )
        df[col] = new.astype(float)

    for col in bundle["cat_cols"]:
        df[col] = df[col].fillna("Unknown").astype(str)

    if "transaction_id" not in df:
        df["transaction_id"] = [
            f"row-{h:x}"
            for h in pd.util.hash_pandas_object(df[bundle["raw_cols"]], index=False)
        ]
    else:
        blank_id = df["transaction_id"].isna() | (df["transaction_id"].astype(str).str.strip() == "")
        if blank_id.any():
            raise ValueError("Some transaction_id values are blank. Fill them in.")
    df["transaction_id"] = df["transaction_id"].astype(str)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Alert Triage & Counterfactual Scoring
# ---------------------------------------------------------------------------
ACTIONABLE = {
    "auth_method": "Ask for stronger authentication",
    "billing_shipping_mismatch": "Verify the shipping address",
}


def find_amount_column(raw_cols: list[str]) -> str | None:
    for c in raw_cols:
        if any(k in c.lower() for k in ["amount", "amt", "value", "total"]):
            return c
    return None


def label(col: str) -> str:
    names = {
        "amount_usd": "Amount (USD)",
        "distance_from_home_km": "Distance from home (km)",
        "account_balance_usd": "Account balance (USD)",
        "cvv_retry_count": "CVV retries",
    }
    return names.get(col, col.replace("_", " ").capitalize())


def classify_smart_alert(
    row: pd.Series,
    prob: float,
    threshold: float,
    high_value_cutoff: float,
    amount_col: str | None,
    velocity_cutoff: float = float("inf"),
) -> dict:
    amount_val = (
        float(row[amount_col])
        if amount_col and amount_col in row and pd.notna(row[amount_col])
        else 0.0
    )
    reasons = []
    extreme_score = max(0.85, threshold + (1.0 - threshold) / 2)

    if prob >= extreme_score:
        reasons.append("EXTREME_MODEL_SCORE")
    elif prob >= threshold:
        reasons.append("THRESHOLD_EXCEEDED")
    elif prob >= threshold * 0.5:
        reasons.append("BORDERLINE_SCORE")

    if amount_col and amount_val >= high_value_cutoff:
        reasons.append("HIGH_TICKET_EXPOSURE")

    for col in row.index:
        low = col.lower()
        try:
            num_v = float(row[col])
        except (TypeError, ValueError):
            num_v = 0.0

        if low == "velocity_score" and num_v >= velocity_cutoff:
            reasons.append("VELOCITY_SPIKE")
        elif low == "ip_country_mismatch" and num_v >= 1:
            reasons.append("IP_COUNTRY_MISMATCH")
        elif low == "billing_shipping_mismatch" and num_v >= 1:
            reasons.append("ADDRESS_MISMATCH")
        elif low == "is_foreign_transaction" and num_v >= 1:
            reasons.append("CROSS_BORDER")
        elif low == "time_of_day_hour" and (num_v <= 5 or num_v >= 23) and prob >= threshold * 0.5:
            reasons.append("OFF_HOURS_ACTIVITY")

    exposure_mult = 1.0 + np.log1p(max(amount_val, 0.0)) / 10.0
    priority_score = float(min(100.0, prob * 100.0 * exposure_mult))

    if prob >= extreme_score or (prob >= threshold and amount_val >= high_value_cutoff):
        severity = "Critical (P1)"
        action = "Recommend: block and verify by SMS"
    elif prob >= threshold:
        severity = "High (P2)"
        action = "Recommend: hold for review (15m SLA)"
    elif prob >= threshold * 0.5 or (amount_val >= high_value_cutoff * 1.5 and prob >= 0.20):
        severity = "Elevated (P3)"
        action = "Recommend: 3DS check"
    else:
        severity = "Nominal"
        action = "Recommend: approve"

    return {
        "alert_severity": severity,
        "recommended_action": action,
        "priority_score": round(priority_score, 1),
        "exposure_amount": round(amount_val, 2),
        "reason_codes": ", ".join(dict.fromkeys(reasons)) if reasons else "NORMAL_PATTERN",
    }


def build_preset(bundle: dict, mode: str) -> dict:
    """Start from a typical legitimate payment, then change only what the preset names."""
    row = dict(bundle["baseline_row"])
    stats = bundle["num_defaults"]
    amount_col = find_amount_column(bundle["raw_cols"])

    if mode == "high_amount" and amount_col and amount_col in stats:
        row[amount_col] = round(stats[amount_col]["q95"] * 2.5, 2)
    elif mode == "unusual_pattern":
        for col in bundle["num_cols"]:
            if any(k in col for k in ["amount", "distance", "velocity", "retry", "count", "risk"]):
                row[col] = round(max(stats[col]["max"], stats[col]["q95"] * 2.0), 2)
        if "time_of_day_hour" in row:
            row["time_of_day_hour"] = 3.0
        if "hours_since_last_txn" in row:
            row["hours_since_last_txn"] = 0.5
        for col in bundle["bool_cols"]:
            row[col] = 1
        for col, value in [("auth_method", "No Authentication"), ("merchant_category", "Crypto Exchange")]:
            if value in bundle["cat_options"].get(col, []):
                row[col] = value
    return row


def row_drivers(work: pd.DataFrame, probs: np.ndarray, bundle: dict, predict, chunk: int = 500) -> np.ndarray:
    """Per-row change in probability when each feature is set to the baseline."""
    cols, out = bundle["raw_cols"], []
    for start in range(0, len(work), chunk):
        part = work.iloc[start : start + chunk][cols]
        variants = pd.concat(
            [part.assign(**{c: bundle["baseline_row"][c]}) for c in cols],
            ignore_index=True,
        )
        variants = variants.astype(part.dtypes.to_dict())
        cf = np.asarray(predict(variants, bundle)).reshape(len(cols), len(part))
        out.append(probs[start : start + chunk, None] - cf.T)
    return np.vstack(out)


def score(work: pd.DataFrame, bundle: dict, predict, threshold: float, cutoff: float) -> pd.DataFrame:
    cols = bundle["raw_cols"]
    probs = np.asarray(predict(work[cols], bundle), dtype=float)
    deltas = row_drivers(work, probs, bundle, predict)
    amount = find_amount_column(cols)
    velocity = bundle["num_defaults"].get("velocity_score", {}).get("q95", float("inf"))
    alerts = [
        classify_smart_alert(work.iloc[i], probs[i], threshold, cutoff, amount, velocity)
        for i in range(len(work))
    ]
    out = pd.concat([work, pd.DataFrame(alerts, index=work.index)], axis=1)
    out["fraud_probability"] = probs
    out["top_drivers"] = [
        ", ".join(f"{label(cols[k])} ({d[k] * 100:+.1f} pp)" for k in np.argsort(-np.abs(d))[:3])
        for d in deltas
    ]
    return out


# ---------------------------------------------------------------------------
# Drift Detection (PSI & KS)
# ---------------------------------------------------------------------------
def compute_ks_statistic(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    if len(sample_a) == 0 or len(sample_b) == 0:
        return 0.0
    a_sorted = np.sort(sample_a)
    b_sorted = np.sort(sample_b)
    all_vals = np.concatenate([a_sorted, b_sorted])
    cdf_a = np.searchsorted(a_sorted, all_vals, side="right") / len(a_sorted)
    cdf_b = np.searchsorted(b_sorted, all_vals, side="right") / len(b_sorted)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def compute_psi_from_props(ref_props: np.ndarray, cur_props: np.ndarray) -> float:
    ref = np.clip(ref_props, 1e-6, None)
    cur = np.clip(cur_props, 1e-6, None)
    ref = ref / ref.sum()
    cur = cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def classify_psi(psi: float) -> str:
    if psi < 0.10:
        return "Stable"
    if psi < 0.25:
        return "Moderate Shift"
    return "Significant Drift"


def compute_drift_report(df_prod: pd.DataFrame, prod_probs: np.ndarray, bundle: dict) -> dict:
    drift_ref = bundle.get("drift_reference")
    if not drift_ref:
        raise ValueError("Drift reference not found in model bundle. Re-run train.py.")

    rows = []
    for col, ref in drift_ref["num_ref"].items():
        if col not in df_prod.columns:
            continue
        cur_vals = df_prod[col].dropna().to_numpy(dtype=np.float64)
        if len(cur_vals) == 0:
            continue
        edges = np.array(ref["bin_edges"], dtype=np.float64)
        cur_counts, _ = np.histogram(cur_vals, bins=edges)
        psi = compute_psi_from_props(np.array(ref["ref_props"]), cur_counts / max(cur_counts.sum(), 1))
        ks = compute_ks_statistic(np.array(ref["ref_sample"]), cur_vals)
        rows.append(
            {
                "feature": col,
                "type": "numeric",
                "psi": psi,
                "ks_stat": ks,
                "ref_mean": ref["ref_mean"],
                "prod_mean": float(np.mean(cur_vals)),
                "status": classify_psi(psi),
            }
        )

    for col, ref in drift_ref["bool_ref"].items():
        if col not in df_prod.columns:
            continue
        cur_vals = df_prod[col].dropna().to_numpy(dtype=np.float64)
        if len(cur_vals) == 0:
            continue
        p1 = float(np.mean(cur_vals))
        psi = compute_psi_from_props(np.array([ref["p0"], ref["p1"]]), np.array([1.0 - p1, p1]))
        rows.append(
            {
                "feature": col,
                "type": "boolean",
                "psi": psi,
                "ks_stat": abs(p1 - ref["p1"]),
                "ref_mean": ref["p1"],
                "prod_mean": p1,
                "status": classify_psi(psi),
            }
        )

    for col, ref_map in drift_ref["cat_ref"].items():
        if col not in df_prod.columns:
            continue
        vc = df_prod[col].astype(str).value_counts(normalize=True).to_dict()
        keys = sorted(set(ref_map.keys()) | set(vc.keys()))
        ref_arr = np.array([ref_map.get(k, 1e-6) for k in keys], dtype=np.float64)
        cur_arr = np.array([vc.get(k, 1e-6) for k in keys], dtype=np.float64)
        psi = compute_psi_from_props(ref_arr, cur_arr)
        tvd = 0.5 * float(np.sum(np.abs(cur_arr / cur_arr.sum() - ref_arr / ref_arr.sum())))
        rows.append(
            {
                "feature": col,
                "type": "categorical",
                "psi": psi,
                "ks_stat": tvd,
                "ref_mean": np.nan,
                "prod_mean": np.nan,
                "status": classify_psi(psi),
            }
        )

    score_ref = drift_ref["score_ref"]
    s_edges = np.array(score_ref["bin_edges"], dtype=np.float64)
    s_counts, _ = np.histogram(prod_probs, bins=s_edges)
    score_psi = compute_psi_from_props(
        np.array(score_ref["ref_props"]),
        s_counts / max(s_counts.sum(), 1),
    )
    score_ks = compute_ks_statistic(np.array(score_ref["ref_sample"]), prod_probs)

    drift_df = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    max_psi = float(drift_df["psi"].max()) if len(drift_df) else 0.0
    drifted_features = int((drift_df["psi"] >= 0.25).sum()) if len(drift_df) else 0

    if max_psi >= 0.25 or score_psi >= 0.25:
        overall_status = "Significant Drift — Retraining Recommended"
    elif max_psi >= 0.10 or score_psi >= 0.10:
        overall_status = "Moderate Distribution Shift"
    else:
        overall_status = "Healthy — No Significant Drift"

    small_batch = len(df_prod) < 500
    if small_batch:
        overall_status = "Batch too small to judge drift (under 500 rows)"

    return {
        "small_batch": small_batch,
        "feature_table": drift_df,
        "score_psi": score_psi,
        "score_ks": score_ks,
        "score_ref_mean": float(score_ref["ref_mean"]),
        "score_prod_mean": float(np.mean(prod_probs)),
        "max_feature_psi": max_psi,
        "drifted_features": drifted_features,
        "overall_status": overall_status,
        "ref_probs_sample": np.array(score_ref["ref_sample"]),
    }


# ---------------------------------------------------------------------------
# Analyst Decisions Persistence
# ---------------------------------------------------------------------------
def load_decisions(path: Path = DECISIONS) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path, dtype=str)
    except pd.errors.EmptyDataError:
        return {}
    if not {"transaction_id", "triage_status"} <= set(df.columns):
        return {}
    return dict(zip(df["transaction_id"], df["triage_status"]))


def save_decision(txn_id: str, status: str, path: Path = DECISIONS) -> None:
    """One record per transaction: the latest decision replaces the old one."""
    data = load_decisions(path)
    data[str(txn_id)] = status
    pd.DataFrame(data.items(), columns=["transaction_id", "triage_status"]).to_csv(path, index=False)
