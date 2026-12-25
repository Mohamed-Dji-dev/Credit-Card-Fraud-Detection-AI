# Fraud Review: A Supervised Credit-Card Fraud Detection and Analyst Triage System

**Technical Project Report**  
**Author / Contact:** abdoudji45@gmail.com  
**Date:** December 2026  
**Source Modules:** `app.py` · `train.py` · `core.py` · `ui.py` · `tests/test_app.py`  
**Dataset:** `credit_card_fraud_2026.csv` (20,000 rows, 26 columns)  
**Tech Stack:** Python 3 · scikit-learn · PyTorch · Altair · Streamlit  

---

## Abstract

Detecting credit-card fraud with a bare probability score leaves analysts without context on why a transaction was flagged or which alerts deserve attention first. This report presents **Fraud Review**, a supervised machine-learning application that combines fraud classification with practical analyst triage tools. The offline training script (`train.py`) splits transaction data into stratified 70% / 15% / 15% sets, fits leak-free preprocessing on the training set only, and compares class-weighted *Histogram Gradient Boosting*, *Random Forest*, a PyTorch neural network (`SupervisedFraudMLP`), and an HGB+RF ensemble. The best model is selected using validation PR-AUC, its threshold is tuned for F₁, and everything is saved in one `joblib` bundle. The interactive Streamlit application (`app.py`, `core.py`, and `ui.py`) validates uploaded CSV files, groups alerts into four priority tiers, explains each score with counterfactual feature changes, saves analyst decisions without duplicates, provides a what-if simulator, and tracks input and score drift with Population Stability Index (PSI) and Kolmogorov–Smirnov (KS) checks.

**Keywords:** Credit-card fraud detection; Supervised learning; Class imbalance; PR-AUC; Counterfactual explanations; Alert triage; Drift detection; Population Stability Index; Streamlit.

---

## Contents

1. [Introduction & System Overview](#1-introduction--system-overview)
   - [1.1 How the System Works](#11-how-the-system-works)
   - [1.2 Project File Structure](#12-project-file-structure)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Dataset Specification](#4-dataset-specification)
5. [Technology Stack](#5-technology-stack)
6. [Algorithms & Methods](#6-algorithms--methods)
   - [6.1 Preprocessing Pipeline](#61-preprocessing-pipeline)
   - [6.2 Classification Models](#62-classification-models)
   - [6.3 Model Selection & Threshold Tuning](#63-model-selection--threshold-tuning)
   - [6.4 Alert Triage Rules](#64-alert-triage-rules)
   - [6.5 Counterfactual Explanations](#65-counterfactual-explanations)
   - [6.6 Drift Detection](#66-drift-detection)
   - [6.7 Global Feature Importance](#67-global-feature-importance)
7. [Graphical User Interface](#7-graphical-user-interface)
   - [7.1 Application Pages](#71-application-pages)
   - [7.2 Usability, Accessibility & Testing](#72-usability-accessibility--testing)
8. [Key Features Built](#8-key-features-built)
9. [Conclusion](#9-conclusion)
- [References](#references)
- [Appendix A: How to Run the Project](#appendix-a-how-to-run-the-project)

---

## 1. Introduction & System Overview

**Fraud Review** is an end-to-end supervised machine-learning application designed to detect fraudulent credit-card transactions and help analysts review alerts quickly. Instead of only printing a fraud probability, it pairs model scoring with clear risk levels, short feature explanations, analyst decision logging, a what-if simulator, and drift monitoring.

### 1.1 How the System Works

The project consists of two connected stages linked by a single saved model file (`fraud_supervised_2026.joblib`):

1. **Offline training (`train.py`):** Automatically detects numeric, boolean, and categorical columns (excluding `transaction_id` and target `is_fraud`); splits the dataset into a stratified 70% train / 15% validation / 15% test split; fits preprocessing on the training split only; trains three supervised models plus a weighted blend; selects the winner by validation PR-AUC; tunes the decision threshold for maximum validation F₁; evaluates test metrics once; and saves the model, drift reference bins, typical legitimate baseline row, and a 50-row demo CSV.
2. **Interactive web app (`app.py`, `core.py`, `ui.py`):** Validates uploaded CSV files with clear error messages, scores each transaction, assigns a severity tier and recommended action, computes top counterfactual drivers, saves analyst decisions to a CSV log, supports interactive what-if testing, and checks for feature and score drift.

### 1.2 Project File Structure

The Python codebase is organized into four focused source modules plus an automated test suite:

| Path | Role | Main Contents |
| :--- | :--- | :--- |
| `core.py` | Core Logic | Shared file paths, `SupervisedFraudMLP` model class, inference helpers, CSV validation, alert triage rules, counterfactual drivers, PSI/KS drift checks, and CSV decision persistence. |
| `train.py` | Training | Trains HGB, Random Forest, PyTorch MLP, and the HGB+RF blend; selects the winner; saves the model bundle, reference statistics, and 50-row sample CSV. |
| `ui.py` | UI Helpers | Theme-safe CSS with reduced-motion support, KPI card layout, risk badge component, and Altair chart builders. |
| `app.py` | Web App | Streamlit entry point containing the five pages, sidebar controls, caching keyed on model modification time, and filtered CSV queue export. |
| `tests/test_app.py` | Tests | Unit tests for validation, scoring, triage, recourse rules, drift guards, and Streamlit `AppTest` UI smoke tests. |

*Configuration files:* `requirements.txt`, `.gitignore`, `.streamlit/config.toml`, and `README.md`.

---

## 2. Problem Statement

Credit-card fraud detection presents three practical challenges that simple classifier scripts do not solve:

- **Class imbalance:** Fraud accounts for only a small fraction of transactions, so standard accuracy is misleading and unweighted models miss fraudulent cases.
- **Opaque scores:** A raw probability alone does not tell an analyst why a transaction is risky or how urgent it is compared to other flagged transactions.
- **Data drift:** Spending habits and fraud patterns shift over time, which can gradually reduce model reliability if input and score distributions are never monitored.

Because analyst time is limited, a useful system must rank alerts by risk and amount, explain each flag in plain terms, and record review decisions in one place.

---

## 3. Objectives

1. Train and compare supervised classifiers on imbalanced data, choosing the best model by validation **PR-AUC**.
2. Tune the default decision threshold on validation data and allow interactive adjustment with a reset control.
3. Convert fraud probabilities into prioritized, exposure-weighted alert tiers with recommended actions and reason codes.
4. Explain each individual prediction in clear percentage-point contributions relative to normal transactions.
5. Save analyst decisions (*Confirmed fraud*, *False positive*, *Escalated*) without duplicates per transaction.
6. Provide a what-if simulator that suggests only realistic, actionable adjustments.
7. Monitor input feature drift and score drift against saved training distributions.
8. Validate uploaded CSV files clearly, reporting missing columns, blank IDs, and invalid line numbers.

---

## 4. Dataset Specification

Training uses `credit_card_fraud_2026.csv`, referenced from the Kaggle dataset *“Credit Card Fraud Detection 2026”*.

| Property | Value |
| :--- | :--- |
| File name | `credit_card_fraud_2026.csv` (root or `data/` directory) |
| Rows | 20,000 transactions |
| Columns | 26 total (24 input features + 1 ID + 1 label) |
| Target label | `is_fraud` (integer: `1` = fraud, `0` = legitimate) |
| Identifier (dropped) | `transaction_id` (kept for display and logging, excluded from model input) |
| Train / Val / Test split | 70% / 15% / 15% stratified on `is_fraud`, random seed `42` |

*The exact fraud rate observed in the training file is printed during training and saved in the bundle as `train_fraud_rate`.*

| Group | Columns | Types |
| :--- | :--- | :--- |
| **Payment** | `amount_usd`, `merchant_category`, `card_type`, `auth_method`, `channel`, `merchant_risk_score` | float, string |
| **Customer / Account** | `customer_age`, `card_age_months`, `account_balance_usd`, `prior_disputes` | integer, float |
| **Device / Network** | `device_type`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_foreign_transaction` | string, boolean |
| **Behaviour / Velocity** | `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `cvv_retry_count`, `velocity_score`, `is_new_merchant`, `time_of_day_hour`, `day_of_week` | float, integer, boolean |
| **Threat Flag** | `is_ai_generated_scam_attempt` | boolean |
| **Identifier & Label** | `transaction_id` (ID, dropped), `is_fraud` (target) | string / int |

---

## 5. Technology Stack

The system is built entirely with standard open-source Python tools listed in `requirements.txt`:

| Layer | Technology | Use |
| :--- | :--- | :--- |
| Language | Python 3 | All training, scoring, UI, and test code |
| Data Handling | pandas (≥2.1), NumPy (≥1.26) | CSV loading, validation, and array calculations |
| Classical ML | scikit-learn (≥1.4) | Preprocessing pipeline, HGB, Random Forest, metrics |
| Deep Learning | PyTorch (≥2.2) | Class-weighted neural network (`SupervisedFraudMLP`) |
| Persistence | joblib (≥1.3) | Saves model, preprocessor, and reference data in one file |
| Web App | Streamlit (≥1.35) | Interactive 5-page analyst dashboard |
| Charts | Altair (≥5.0) | Severity bar chart, score histogram, and PSI chart |
| Decision Log | CSV | Stores analyst verdicts in `analyst_decisions.csv` |
| Testing | `unittest`, Streamlit `AppTest` | Automated logic and UI smoke tests |

---

## 6. Algorithms & Methods

### 6.1 Preprocessing Pipeline

A scikit-learn `ColumnTransformer` is fitted on the training split only and reused during validation, testing, and app scoring to prevent data leakage:

| Column Type | Steps | Why It Is Used |
| :--- | :--- | :--- |
| **Numeric** | Median imputation → `RobustScaler` | Handles extreme amounts and skewed distributions reliably. |
| **Boolean** | Most-frequent imputation | Keeps clean binary `0 / 1` values. |
| **Categorical** | Most-frequent imputation → One-Hot (`handle_unknown="ignore"`) | Safely processes categories not seen during training. |

### 6.2 Classification Models

Four supervised candidates are trained and compared on the same preprocessed features:

| Model | Main Settings |
| :--- | :--- |
| **HistGradientBoosting (HGB)** | 350 iterations, learning rate 0.05, 63 max leaves, min. 20 samples/leaf, L2 = 1.0, balanced class weights, early stopping. |
| **Random Forest (RF)** | 250 trees, max depth 16, min. 2 samples/leaf, `balanced_subsample` class weights. |
| **Supervised MLP (PyTorch)** | Two-hidden-layer neural network with BatchNorm, SiLU, Dropout, and weighted loss. |
| **Blend (Ensemble)** | Weighted probability average: `p_blend = 0.65 * p_HGB + 0.35 * p_RF`. |

For `d` preprocessed input features, `SupervisedFraudMLP` sets hidden sizes to `h1 = max(64, min(128, 2d))` and `h2 = max(32, floor(h1 / 2))`:

`Linear(d, h1) → BatchNorm → SiLU → Dropout(0.20) → Linear(h1, h2) → BatchNorm → SiLU → Dropout(0.15) → Linear(h2, 1) → σ(z)`

To handle class imbalance during MLP training, binary cross-entropy loss weights the positive (fraud) class with a capped ratio:

```text
w_+ = min(N_neg / N_pos, 50)                                      (1)
```

Training runs with AdamW (learning rate 2×10⁻³, weight decay 10⁻⁴), cosine annealing (up to 35 epochs, batch size 256), and early stopping on validation PR-AUC (patience 8), restoring the best epoch weights.

### 6.3 Model Selection & Threshold Tuning

Candidates are compared using validation **PR-AUC** (average precision), which gives a clear picture of fraud-detection quality when positive cases are rare [3]. The ensemble blend is chosen if its validation PR-AUC matches or beats the best single model. The default threshold `τ` is chosen on the validation precision–recall curve to maximize F₁:

```text
F_1(τ) = (2 * P(τ) * R(τ)) / (P(τ) + R(τ))                        (2)
```

The test split is held out and evaluated once to report final PR-AUC, ROC-AUC, F₁, and the confusion matrix.

### 6.4 Alert Triage Rules

Given probability `p`, threshold `τ`, transaction amount `a`, and high-value cutoff `c` (default: 95th percentile of training amount, editable in the sidebar), the extreme-score level is:

```text
e = max(0.85, τ + (1 - τ) / 2)                                    (3)
```

| Severity | Condition | Recommended Action |
| :--- | :--- | :--- |
| **Critical (P1)** | `p >= e`, or (`p >= τ` and `a >= c`) | Block and verify by SMS |
| **High (P2)** | `p >= τ` | Hold for review (15 min SLA) |
| **Elevated (P3)** | `p >= τ/2`, or (`a >= 1.5c` and `p >= 0.20`) | 3DS check |
| **Nominal** | Otherwise | Approve |

The alert queue is sorted from highest to lowest using an exposure-weighted priority score so larger potential losses appear first:

```text
priority = min(100, 100 * p * (1 + ln(1 + a) / 10))               (4)
```

Rule-based reason codes attached to flagged alerts include:

`EXTREME_MODEL_SCORE`, `THRESHOLD_EXCEEDED`, `HIGH_TICKET_EXPOSURE`, `IP_COUNTRY_MISMATCH`, `ADDRESS_MISMATCH`, `CROSS_BORDER`, `VELOCITY_SPIKE`, `OFF_HOURS_ACTIVITY`

### 6.5 Counterfactual Explanations

To explain why a transaction `x` received score `p(x)`, each feature `j` is replaced one at a time by its baseline value `b_j` (the median or mode from legitimate training transactions). The contribution is the change in predicted probability [7]:

```text
Δ_j = p(x) - p(x_{j ← b_j})                                       (5)
```

The top three features with the largest `|Δ_j|` are shown in percentage points (pp). Calculations run in chunks of **500 rows** to keep memory use low.

### 6.6 Drift Detection

Training saves reference bins for each feature (deciles for numbers, 0/1 splits for booleans, category frequencies for text) and for predicted probabilities. With reference proportions `r_i` and current batch proportions `q_i` (clipped at 10⁻⁶), the Population Stability Index (PSI) [4] is:

```text
PSI = Σ_i (q_i - r_i) * ln(q_i / r_i)                             (6)
```

Features are labelled *Stable* below `0.10`, *Moderate Shift* between `0.10` and `0.25`, and *Significant Drift* at `0.25` or above. Numeric features also report the Kolmogorov–Smirnov (KS) statistic `max_x |F_ref(x) - F_cur(x)|` [5], and categorical features report total variation distance. Batches with fewer than **500 rows** are skipped as too small to judge reliably.

### 6.7 Global Feature Importance

For tree-based models, global importance is computed via permutation importance (average precision, 5 repeats, up to 4,000 validation rows), summing one-hot encoded columns back to their original raw feature name.

> **Note for MLP Model:** When `SupervisedFraudMLP` is the selected model, permutation importance is skipped and all features receive equal placeholder weight in the chart. A caption on the *Model info* page notes this behavior directly.

---

## 7. Graphical User Interface

### 7.1 Application Pages

The web app uses a sidebar for page navigation, CSV upload (defaulting to the bundled 50-row sample), the probability threshold slider with a *Reset to optimal* button, and the high-value cutoff. Both Light and Dark themes are supported through Streamlit's theme settings, and severity badges combine colour with icons so colour is never the only cue.

| Page | What Analysts Can Do |
| :--- | :--- |
| **Alert queue** | View KPI cards (in view, critical count, total amount); filter by severity, status, or text search; export the filtered queue to CSV; click any row to inspect its risk badge, recommended action, reasons, top drivers, and raw fields; save a decision (*Confirmed fraud*, *False positive*, or *Escalated*). |
| **Overview** | Review summary KPIs (transactions, fraud alerts, flagged amount, plus precision and recall when labels are present), an alert-severity bar chart, and a score histogram with the threshold line. |
| **Simulator** | Edit transaction inputs across four tabs (*Payment*, *Customer*, *Device*, *History*), load presets (*Typical*, *High amount*, *Unusual*), score live, and read actionable tips that lower the score below the threshold. |
| **Drift** | Inspect overall batch status, score PSI, count of drifted features, a ranked top-10 PSI bar chart, and the full feature drift table. |
| **Model info** | View the selected model name, compare all trained candidates, and inspect the top-10 global feature importances. |

### 7.2 Usability, Accessibility & Testing

- **Clear error messages:** Invalid CSV uploads report exact missing column names, blank IDs, or the first invalid file line number.
- **Fast caching & clean resets:** Scores are cached and recomputed only when data, threshold, cutoff, or model modification time changes; table keys reset selection automatically after filtering.
- **Theme & motion support:** Light theme is set as default in `.streamlit/config.toml` with Dark mode supported via Streamlit settings, and animations respect `prefers-reduced-motion`.
- **Automated tests:** `tests/test_app.py` runs unit tests on validation, triage rules, actionable simulator advice, decision logging, and drift guards, alongside Streamlit `AppTest` UI checks.

---

## 8. Key Features Built

In summary, Fraud Review delivers the following integrated capabilities:

1. **Multi-model supervised training:** Compares HistGradientBoosting, Random Forest, a PyTorch MLP, and an HGB+RF blend using validation PR-AUC and a single held-out test evaluation.
2. **Leak-free preprocessing:** Fits imputation, scaling, and encoding strictly on the training split.
3. **Smart alert triage:** Converts probabilities and transaction amounts into P1–P3 / Nominal tiers, actions, reason codes, and priority rankings.
4. **Counterfactual explanations:** Shows the top three percentage-point feature drivers per transaction, processed in 500-row chunks.
5. **Actionable what-if simulator:** Provides training-based presets and tests only practical changes an issuer can request.
6. **Interactive threshold control:** Adjusts alert sensitivity live with a one-click reset to the optimal validation threshold.
7. **Persistent decision log & CSV export:** Saves de-duplicated analyst verdicts and exports filtered alert queues directly to CSV.
8. **Built-in drift monitoring:** Tracks PSI and KS / total variation distance against training references, skipping batches under 500 rows.
9. **Strict input validation:** Catches missing columns, invalid values with line numbers, and blank transaction IDs before scoring.
10. **Automated verification:** Includes both unit tests and headless Streamlit UI tests in `tests/test_app.py`.

---

## 9. Conclusion

Fraud Review brings supervised fraud detection together with the tools an analyst needs to act on every prediction: prioritized alerts, plain-language feature explanations, saved decisions, interactive what-if testing, and drift checks. Packaged into a clean, well-tested four-module Python application, it provides a complete, reproducible workflow from raw labeled data to day-to-day transaction review.

---

## References

1. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
2. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.
3. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432.
4. Siddiqi, N. (2017). *Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards* (2nd ed.). John Wiley & Sons.
5. Massey, F. J. (1951). The Kolmogorov-Smirnov test for goodness of fit. *Journal of the American Statistical Association*, 46(253), 68–78.
6. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization (AdamW). *ICLR*.
7. Wachter, S., Mittelstadt, B., & Russell, C. (2017). Counterfactual explanations without opening the black box. *Harvard Journal of Law & Technology*, 31(2), 841–887.
8. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*, 32.
9. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.

---

## Appendix A: How to Run the Project

```bash
# 1. Create a virtual environment and install packages
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Place credit_card_fraud_2026.csv in root (or data/) and train
python train.py

# 3. Start the Streamlit web application
streamlit run app.py

# 4. Run the automated test suite
python -m unittest discover -s tests
```

Training prints the exact `train_fraud_rate`, validation PR-AUC comparison, selected threshold `τ`, and test metrics, saving them inside `fraud_supervised_2026.joblib`.
