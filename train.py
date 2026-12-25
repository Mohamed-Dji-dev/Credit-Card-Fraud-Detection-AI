from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from core import MODEL, ROOT, SAMPLE, SupervisedFraudMLP


def find_dataset_path() -> Path:
    candidates = [
        ROOT / "credit_card_fraud_2026.csv",
        ROOT / "data" / "credit_card_fraud_2026.csv",
        ROOT.parent / "credit_card_fraud_2026.csv",
        Path("credit_card_fraud_2026.csv"),
        Path("/kaggle/input/datasets/uditjain13/credit-card-fraud-detection-2026/credit_card_fraud_2026.csv"),
        Path("/kaggle/input/credit-card-fraud-detection-2026/credit_card_fraud_2026.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find credit_card_fraud_2026.csv. Place it next to train.py (or in data/) and re-run."
    )


def infer_schema(df: pd.DataFrame) -> tuple[str, list[str], list[str], list[str]]:
    target_candidates = ["is_fraud", "Class", "fraud", "target"]
    target_col = next((c for c in target_candidates if c in df.columns), None)
    if target_col is None:
        raise ValueError(f"Target column not found. Expected one of {target_candidates}, got {list(df.columns)}")

    drop_cols = {target_col, "id", "transaction_id", "customer_id", "card_id", "timestamp"}
    raw_cols = [c for c in df.columns if c not in drop_cols]

    bool_cols = [c for c in raw_cols if pd.api.types.is_bool_dtype(df[c])]
    cat_cols, num_cols = [], []

    for c in raw_cols:
        if c in bool_cols:
            continue
        s = df[c]
        is_cat = (
            pd.api.types.is_object_dtype(s)
            or pd.api.types.is_string_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype)
        )
        if not is_cat and pd.api.types.is_numeric_dtype(s):
            num_cols.append(c)
        else:
            cat_cols.append(c)

    return target_col, num_cols, bool_cols, cat_cols


def build_preprocessor(num_cols: list[str], bool_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if num_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ])
        transformers.append(("num", num_pipe, num_cols))
    if bool_cols:
        bool_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ])
        transformers.append(("bool", bool_pipe, bool_cols))
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def tune_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    if len(thresholds) == 0:
        return 0.5, 0.0
    p, r = precision[:-1], recall[:-1]
    f1_arr = np.where((p + r) > 0, 2 * p * r / np.clip(p + r, 1e-12, None), 0.0)
    best_idx = int(np.argmax(f1_arr))
    return float(thresholds[best_idx]), float(f1_arr[best_idx])


def train_supervised_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    epochs: int = 35,
) -> tuple[SupervisedFraudMLP, np.ndarray]:
    pos_count = max(float((y_train == 1).sum()), 1.0)
    neg_count = max(float((y_train == 0).sum()), 1.0)
    pos_weight = torch.tensor([min(neg_count / pos_count, 50.0)], dtype=torch.float32, device=device)

    model = SupervisedFraudMLP(input_dim=X_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=256, shuffle=True, drop_last=False)
    val_x_t = torch.from_numpy(X_val).to(device)

    best_pr_auc = -1.0
    best_state = None
    best_val_probs = None
    patience, wait = 8, 0

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(val_x_t)).cpu().numpy()
        val_pr_auc = float(average_precision_score(y_val, val_probs))

        if val_pr_auc > best_pr_auc + 1e-4:
            best_pr_auc = val_pr_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs = val_probs
            wait = 0
        else:
            wait += 1

        if epoch == 1 or epoch % 10 == 0:
            print(f"Supervised MLP Epoch {epoch:02d} | Val PR-AUC: {val_pr_auc:.4f}")

        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_val_probs


def predict_mlp_proba(
    model: SupervisedFraudMLP,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            bx = torch.from_numpy(X[start : start + batch_size]).to(device)
            probs.append(torch.sigmoid(model(bx)).cpu().numpy())
    return np.concatenate(probs, axis=0)


def build_drift_reference(
    X_train_df: pd.DataFrame,
    num_cols: list[str],
    bool_cols: list[str],
    cat_cols: list[str],
    val_probs: np.ndarray,
    seed: int = 42,
) -> dict:
    """Capture training reference histograms, quantiles, and score distributions for PSI/KS checks."""
    num_ref = {}
    for col in num_cols:
        vals = X_train_df[col].dropna().to_numpy(dtype=np.float64)
        if len(vals) == 0:
            continue
        edges = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, 11)))
        if len(edges) < 3:
            edges = np.linspace(float(vals.min()) - 1e-6, float(vals.max()) + 1e-6, 6)
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(vals, bins=edges)
        props = np.clip(counts / max(counts.sum(), 1), 1e-6, None)
        sample_vals = (
            vals
            if len(vals) <= 2000
            else np.random.default_rng(seed).choice(vals, size=2000, replace=False)
        )
        num_ref[col] = {
            "bin_edges": edges.tolist(),
            "ref_props": props.tolist(),
            "ref_mean": float(np.mean(vals)),
            "ref_std": float(np.std(vals)),
            "ref_sample": sample_vals.tolist(),
        }

    bool_ref = {}
    for col in bool_cols:
        vals = X_train_df[col].dropna().to_numpy(dtype=np.float64)
        p1 = float(np.mean(vals)) if len(vals) else 0.0
        bool_ref[col] = {"p0": max(1.0 - p1, 1e-6), "p1": max(p1, 1e-6)}

    cat_ref = {}
    for col in cat_cols:
        vc = X_train_df[col].astype(str).value_counts(normalize=True)
        cat_ref[col] = {str(k): max(float(v), 1e-6) for k, v in vc.items()}

    score_edges = [-np.inf, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, np.inf]
    s_counts, _ = np.histogram(val_probs, bins=score_edges)
    s_props = np.clip(s_counts / max(s_counts.sum(), 1), 1e-6, None)

    return {
        "num_ref": num_ref,
        "bool_ref": bool_ref,
        "cat_ref": cat_ref,
        "score_ref": {
            "bin_edges": score_edges,
            "ref_props": s_props.tolist(),
            "ref_mean": float(np.mean(val_probs)),
            "ref_sample": val_probs[:2000].tolist(),
        },
        "ref_row_count": int(len(X_train_df)),
    }


def main(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    csv_path = find_dataset_path()
    df = pd.read_csv(csv_path)
    target_col, num_cols, bool_cols, cat_cols = infer_schema(df)

    for bcol in bool_cols:
        df[bcol] = df[bcol].astype(np.float32)
    for ccol in cat_cols:
        df[ccol] = df[ccol].astype(str)

    raw_cols = num_cols + bool_cols + cat_cols
    X = df[raw_cols].copy()
    y = df[target_col].astype(int).values

    X_train_df, X_temp_df, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_val_df, X_test_df, y_val, y_test = train_test_split(
        X_temp_df, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    preprocessor = build_preprocessor(num_cols, bool_cols, cat_cols)
    X_train_proc = preprocessor.fit_transform(X_train_df).astype(np.float32)
    X_val_proc = preprocessor.transform(X_val_df).astype(np.float32)
    X_test_proc = preprocessor.transform(X_test_df).astype(np.float32)
    processed_feature_names = preprocessor.get_feature_names_out().tolist()

    cat_options = {}
    if cat_cols:
        ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
        for col, cats in zip(cat_cols, ohe.categories_):
            cat_options[col] = [str(c) for c in cats]

    num_defaults = {}
    for col in num_cols:
        s = X_train_df[col].dropna()
        num_defaults[col] = {
            "min": float(s.min()) if len(s) else 0.0,
            "max": float(s.max()) if len(s) else 100.0,
            "median": float(s.median()) if len(s) else 0.0,
            "q95": float(np.percentile(s, 95)) if len(s) else 0.0,
        }

    bool_defaults = {col: int(round(float(X_train_df[col].mean()))) for col in bool_cols}

    normal_train_df = X_train_df[y_train == 0]
    baseline_row = {}
    for col in num_cols:
        baseline_row[col] = float(normal_train_df[col].median())
    for col in bool_cols:
        baseline_row[col] = float(round(float(normal_train_df[col].mean())))
    for col in cat_cols:
        mode_s = normal_train_df[col].mode()
        baseline_row[col] = str(mode_s.iloc[0]) if len(mode_s) else cat_options[col][0]

    hgb = HistGradientBoostingClassifier(
        max_iter=350,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=20,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    hgb.fit(X_train_proc, y_train)
    hgb_val_probs = hgb.predict_proba(X_val_proc)[:, 1]
    hgb_test_probs = hgb.predict_proba(X_test_proc)[:, 1]

    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(X_train_proc, y_train)
    rf_val_probs = rf.predict_proba(X_val_proc)[:, 1]
    rf_test_probs = rf.predict_proba(X_test_proc)[:, 1]

    mlp_model, mlp_val_probs = train_supervised_mlp(
        X_train_proc, y_train, X_val_proc, y_val, device=device
    )
    mlp_test_probs = predict_mlp_proba(mlp_model, X_test_proc, device=device)

    candidates = {
        "HistGradientBoosting": (hgb_val_probs, hgb_test_probs),
        "RandomForest": (rf_val_probs, rf_test_probs),
        "SupervisedMLP": (mlp_val_probs, mlp_test_probs),
    }

    comparison = {}
    best_name = None
    best_val_pr_auc = -1.0

    for name, (v_probs, t_probs) in candidates.items():
        v_pr = float(average_precision_score(y_val, v_probs))
        th, v_f1 = tune_threshold(y_val, v_probs)
        t_pred = (t_probs >= th).astype(int)
        comparison[name] = {
            "val_pr_auc": v_pr,
            "val_f1": v_f1,
            "threshold": th,
            "test_pr_auc": float(average_precision_score(y_test, t_probs)),
            "test_roc_auc": float(roc_auc_score(y_test, t_probs)),
            "test_f1": float(f1_score(y_test, t_pred)),
        }
        if v_pr > best_val_pr_auc:
            best_val_pr_auc = v_pr
            best_name = name

    blend_val_probs = 0.65 * hgb_val_probs + 0.35 * rf_val_probs
    blend_test_probs = 0.65 * hgb_test_probs + 0.35 * rf_test_probs
    blend_val_pr = float(average_precision_score(y_val, blend_val_probs))
    blend_th, blend_val_f1 = tune_threshold(y_val, blend_val_probs)
    blend_test_pred = (blend_test_probs >= blend_th).astype(int)
    comparison["Ensemble_HGB_RF"] = {
        "val_pr_auc": blend_val_pr,
        "val_f1": blend_val_f1,
        "threshold": blend_th,
        "test_pr_auc": float(average_precision_score(y_test, blend_test_probs)),
        "test_roc_auc": float(roc_auc_score(y_test, blend_test_probs)),
        "test_f1": float(f1_score(y_test, blend_test_pred)),
    }

    if blend_val_pr >= best_val_pr_auc:
        selected_model_type = "ensemble_hgb_rf"
        best_name = "Ensemble_HGB_RF"
        best_threshold, best_val_f1, best_val_pr_auc = blend_th, blend_val_f1, blend_val_pr
        val_probs_selected, test_probs = blend_val_probs, blend_test_probs
    elif best_name == "SupervisedMLP":
        selected_model_type = "supervised_mlp"
        best_threshold = comparison["SupervisedMLP"]["threshold"]
        best_val_f1 = comparison["SupervisedMLP"]["val_f1"]
        val_probs_selected, test_probs = mlp_val_probs, mlp_test_probs
    elif best_name == "RandomForest":
        selected_model_type = "random_forest"
        best_threshold = comparison["RandomForest"]["threshold"]
        best_val_f1 = comparison["RandomForest"]["val_f1"]
        val_probs_selected, test_probs = rf_val_probs, rf_test_probs
    else:
        selected_model_type = "hist_gradient_boosting"
        best_threshold = comparison["HistGradientBoosting"]["threshold"]
        best_val_f1 = comparison["HistGradientBoosting"]["val_f1"]
        val_probs_selected, test_probs = hgb_val_probs, hgb_test_probs

    y_test_pred = (test_probs >= best_threshold).astype(int)
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_roc_auc = float(roc_auc_score(y_test, test_probs))
    test_f1 = float(f1_score(y_test, y_test_pred))
    cm = confusion_matrix(y_test, y_test_pred)

    print(f"\nSelected Best Model: {best_name}")
    print(f"Train fraud rate: {np.mean(y_train):.4%}")
    print(f"Test PR-AUC: {test_pr_auc:.4f} | Test ROC-AUC: {test_roc_auc:.4f} | Test F1: {test_f1:.4f}")
    print("Test Confusion Matrix:\n", cm)
    print("\nTest Classification Report:\n", classification_report(y_test, y_test_pred, digits=4))

    perm_est = hgb if selected_model_type in {"ensemble_hgb_rf", "hist_gradient_boosting"} else rf
    if selected_model_type != "supervised_mlp":
        perm = permutation_importance(
            perm_est,
            X_val_proc[: min(len(X_val_proc), 4000)],
            y_val[: min(len(y_val), 4000)],
            scoring="average_precision",
            n_repeats=5,
            random_state=seed,
            n_jobs=-1,
        )
        proc_imp = np.maximum(perm.importances_mean, 0.0)
    else:
        proc_imp = np.ones(len(processed_feature_names), dtype=np.float32)

    global_raw_importance = {}
    for raw_name in raw_cols:
        idxs = [
            p_idx
            for p_idx, p_name in enumerate(processed_feature_names)
            if p_name.split("__", 1)[-1] == raw_name
            or p_name.split("__", 1)[-1].startswith(f"{raw_name}_")
        ]
        global_raw_importance[raw_name] = float(proc_imp[idxs].sum()) if idxs else 0.0

    drift_reference = build_drift_reference(
        X_train_df=X_train_df,
        num_cols=num_cols,
        bool_cols=bool_cols,
        cat_cols=cat_cols,
        val_probs=val_probs_selected,
        seed=seed,
    )

    sample_df = X_test_df.copy()
    sample_df[target_col] = y_test
    normal_samples = sample_df[sample_df[target_col] == 0].head(35)
    fraud_samples = sample_df[sample_df[target_col] == 1].head(15)
    sample_mix = pd.concat([normal_samples, fraud_samples], ignore_index=True).sample(
        frac=1.0, random_state=seed
    )
    sample_mix.to_csv(SAMPLE, index=False)

    bundle = {
        "selected_model_name": best_name,
        "selected_model_type": selected_model_type,
        "hgb_model": hgb,
        "rf_model": rf,
        "mlp_state_dict": {k: v.cpu() for k, v in mlp_model.state_dict().items()},
        "input_dim": X_train_proc.shape[1],
        "preprocessor": preprocessor,
        "threshold": float(best_threshold),
        "baseline_prob": float(np.mean(val_probs_selected)),
        "target_col": target_col,
        "raw_cols": raw_cols,
        "num_cols": num_cols,
        "bool_cols": bool_cols,
        "cat_cols": cat_cols,
        "cat_options": cat_options,
        "num_defaults": num_defaults,
        "bool_defaults": bool_defaults,
        "baseline_row": baseline_row,
        "processed_feature_names": processed_feature_names,
        "global_raw_importance": global_raw_importance,
        "drift_reference": drift_reference,
        "comparison": comparison,
        "confusion_matrix": cm.tolist(),
        "metrics": {
            "val_pr_auc": float(best_val_pr_auc),
            "test_pr_auc": float(test_pr_auc),
            "test_roc_auc": float(test_roc_auc),
            "test_f1": float(test_f1),
            "train_fraud_rate": float(np.mean(y_train)),
        },
    }
    joblib.dump(bundle, MODEL)
    print(f"Saved {MODEL.name} (with drift reference) and {SAMPLE.name}")


if __name__ == "__main__":
    main()
