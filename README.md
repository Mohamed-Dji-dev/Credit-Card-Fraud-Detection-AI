# Fraud Review

An end-to-end supervised credit-card fraud detection and analyst triage system built with Python, scikit-learn, PyTorch, Altair, and Streamlit.

It turns raw transaction CSVs into a prioritized alert queue with plain-English counterfactual driver explanations, persistent analyst decisions, an interactive what-if simulator, and population drift monitoring — organized into a compact, GitHub-ready codebase.

---

## Repository Layout

The original 10-module layout has been consolidated into **4 cohesive source files + 1 test suite** so the project is easier to navigate, maintain, and share on GitHub:

```text
fraud-review/
├── app.py                   # Streamlit analyst UI (Alert queue, Overview, Simulator, Drift, Model info)
├── train.py                 # Offline training pipeline (HGB, Random Forest, PyTorch MLP, HGB+RF blend)
├── core.py                  # Shared paths, inference, CSV validation, alert triage, XAI, drift & decisions
├── ui.py                    # Theme-compatible CSS, KPI cards, risk badge, and Altair charts
├── tests/
│   └── test_app.py          # Unit tests + Streamlit AppTest smoke test
├── docs/
│   ├── Fraud_Review_Academic_Report.pdf  # 9-page typeset academic report (PDF)
│   └── REPORT.md                         # Simplified 9-section report (Markdown)
├── .streamlit/
│   └── config.toml          # Default Light theme configuration (switchable to Dark in Settings)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add the dataset and train the model bundle

Place `credit_card_fraud_2026.csv` in the repository root (or inside `data/credit_card_fraud_2026.csv`), then run:

```bash
python train.py
```

This script:
- Infers numeric, boolean, and categorical feature columns automatically and drops `transaction_id` from model inputs.
- Splits the data **70% train / 15% validation / 15% test** (stratified, seed `42`).
- Fits preprocessing on the training split only (`RobustScaler` for numerics, imputation, and one-hot encoding for categoricals).
- Trains `HistGradientBoostingClassifier`, `RandomForestClassifier`, a PyTorch `SupervisedFraudMLP` (with BatchNorm, SiLU, Dropout, positive-class weighted BCE loss, and early stopping), and a `0.65 HGB + 0.35 RF` probability blend.
- Selects the winner by **validation PR-AUC**, tunes the decision threshold for maximum **validation F1**, evaluates once on the held-out test set, prints `train_fraud_rate` and test metrics, and saves `fraud_supervised_2026.joblib` plus a 50-row demo file (`sample_transactions_2026.csv`).

### 3. Launch the Streamlit app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`). If no CSV is uploaded in the sidebar, the app automatically loads the bundled 50-row demo sample.

> **Light / Dark Theme:** `.streamlit/config.toml` sets a crisp Light default. Users can switch between Light and Dark mode at any time via Streamlit's **Settings → Theme** menu; all translucent KPI cards, risk badges, and Altair charts adapt cleanly to both themes.

### 4. Run automated tests

```bash
python -m unittest discover -s tests
```

This runs both unit tests (validation, scoring, counterfactual drivers, triage rules, drift guards, decision persistence) and Streamlit `AppTest` UI smoke tests (threshold reset and simulator presets).

---

## Application Pages

| Page | Purpose |
| :--- | :--- |
| **Alert queue** | Filter by severity, review status, or free-text search; inspect risk badge, recommended action, reason codes, and top counterfactual drivers; export the filtered queue CSV; record de-duplicated analyst decisions (`Confirmed fraud`, `False positive`, `Escalated`). |
| **Overview** | High-level KPIs, alert breakdown by severity, probability histogram with threshold marker, and precision/recall when ground-truth `is_fraud` labels are included. |
| **Simulator** | Edit a single transaction across Payment, Customer, Device, and History tabs, load `Typical` / `High amount` / `Unusual` presets, score live, and see actionable what-if advice that could lower the score below the threshold. |
| **Drift** | Compare an uploaded batch against saved training reference statistics using **PSI** and **KS / total variation distance** for features and predicted scores (batches under 500 rows are safely flagged as too small). |
| **Model info** | Inspect the selected winning model, candidate comparison table, and top-10 global feature importances (with an explicit caveat when the PyTorch MLP wins, since permutation importance is only computed for tree models). |

---

## Dataset Specification

Expected CSV: `credit_card_fraud_2026.csv` (referenced from the Kaggle dataset *Credit Card Fraud Detection 2026* — 20,000 rows, 26 columns):

| Group | Columns | Type |
| :--- | :--- | :--- |
| **Identifier** | `transaction_id` *(excluded from features)* | string / int |
| **Payment** | `amount_usd`, `merchant_category`, `card_type`, `auth_method`, `channel`, `merchant_risk_score` | float, string |
| **Customer / account** | `customer_age`, `card_age_months`, `account_balance_usd`, `prior_disputes` | integer, float |
| **Device / network** | `device_type`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_foreign_transaction` | string, boolean |
| **Behaviour / velocity** | `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `cvv_retry_count`, `velocity_score`, `is_new_merchant`, `time_of_day_hour`, `day_of_week` | float, integer, boolean |
| **Threat flag** | `is_ai_generated_scam_attempt` | boolean |
| **Target** | `is_fraud` (`1` = fraud, `0` = legitimate) | integer |

The exact fraud rate is printed during training and stored inside the bundle as `train_fraud_rate`.

---

## Key Capabilities & Fixes in This Organized Version

- **Consolidated module layout**: 10 tiny Python files merged into `core.py`, `train.py`, `ui.py`, `app.py`, and `tests/test_app.py`.
- **Single source of truth**: `SupervisedFraudMLP`, file paths, and inference helpers live in `core.py` and are reused by `train.py`, `app.py`, and tests (dead `logistic_regression` inference branch removed).
- **Hardened validation & edge cases**: Blank/whitespace `transaction_id` values are rejected with clear messages, empty `analyst_decisions.csv` files are handled safely, simulator presets look up the detected amount column dynamically, and drift checks guard against batches smaller than 500 rows.
- **CSV export**: Filtered alert queue can be downloaded straight from the UI for reporting or downstream review.
- **Documentation**: See [`docs/REPORT.md`](docs/REPORT.md) for the complete project report covering problem statement, algorithms, math formulas, wireframe, innovations, and future work.

---

## Limitations

- Single-feature counterfactual explanations do not capture multi-feature interactions (SHAP is planned future work).
- Alert severity cutoffs and reason-code rules are heuristic and should be calibrated to business loss/review costs.
- Analyst decisions are stored locally in CSV; replace with a relational database and authentication for multi-analyst production teams.
- Model evaluation uses a stratified random split; a temporal split is recommended when transaction timestamps are available.
