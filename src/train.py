"""Train, benchmark, calibrate and export the churn model.

Run from the project root:
    python -m src.train
"""

import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data_loader import DEFAULT_CUTOFF, PROJECT_ROOT, load_churn_dataset
from src.features import DomainFeatureEngineer, apply_calibrator, fit_platt_calibrator
from src.risk_tiers import TIER_ORDER, assign_risk_tier, compute_tier_cutoffs

MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42
CAPTURE_FRACTIONS = (0.10, 0.20, 0.50)


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Builds a ColumnTransformer handling structural NULLs and rare categories."""
    gap_col = ["avg_days_between_orders"]  # NULL for one-order customers -> sentinel value
    standard_num_cols = [c for c in numeric_cols if c not in gap_col]

    gap_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=999.0)),
            ("scaler", StandardScaler()),
        ]
    )
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(min_frequency=25, handle_unknown="infrequent_if_exist", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("gap", gap_pipeline, gap_col),
            ("num", num_pipeline, standard_num_cols),
            ("cat", cat_pipeline, categorical_cols),
        ]
    )


def build_candidates(scale_pos: float) -> dict:
    return {
        "LogisticRegression": LogisticRegression(
            C=0.2, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.03,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=250,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.03,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=-1,
        ),
    }


def retained_capture(y_true: np.ndarray, risk_score: np.ndarray, fraction: float) -> tuple[float, float]:
    """Share of retained customers found in the lowest-risk `fraction`, and its lift over random."""
    retained = y_true == 0
    lowest = risk_score <= np.quantile(risk_score, fraction)
    captured = float((retained & lowest).sum() / retained.sum())
    return captured, captured / fraction


def bootstrap_auc_ci(y_true: np.ndarray, scores: np.ndarray, n_boot: int = 1000) -> tuple[float, float]:
    """95% bootstrap confidence interval for ROC-AUC."""
    rng = np.random.default_rng(RANDOM_STATE)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) == 2:
            aucs.append(roc_auc_score(y_true[idx], scores[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"1. Loading point-in-time features (cutoff {DEFAULT_CUTOFF}) from SQLite...")
    df = load_churn_dataset(cutoff=DEFAULT_CUTOFF)

    target_col, id_col = "churn", "customer_unique_id"
    categorical_cols = ["customer_state", "primary_payment_type", "primary_category"]

    X = df.drop(columns=[target_col, id_col]).copy()
    for col in categorical_cols:
        X[col] = X[col].astype(str)
    y = df[target_col].to_numpy(dtype=int)
    ids = df[id_col].to_numpy(dtype=str)
    base_churn_rate = float(y.mean())
    print(f"   {len(df):,} customers | churn rate {base_churn_rate:.2%} | retained {int((y == 0).sum()):,}")

    # Stratified 70% train / 15% validation / 15% test
    X_train, X_temp, y_train, y_temp, id_train, id_temp = train_test_split(
        X, y, ids, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test, id_val, id_test = train_test_split(
        X_temp, y_temp, id_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )
    print(f"   Split -> Train {len(X_train):,} | Val {len(X_val):,} | Test {len(X_test):,}")

    engineered_cols = DomainFeatureEngineer().fit_transform(X_train.head()).columns
    numeric_cols = [c for c in engineered_cols if c not in categorical_cols]
    scale_pos = float((y_train == 0).sum() / (y_train == 1).sum())
    candidates = build_candidates(scale_pos)

    def make_pipeline(model) -> Pipeline:
        return Pipeline(
            steps=[
                ("feat_eng", DomainFeatureEngineer()),
                ("prep", build_preprocessor(numeric_cols, categorical_cols)),
                ("model", model),
            ]
        )

    print("\n2. 5-fold stratified cross-validation on the training set...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = {}
    for name, model in candidates.items():
        scores = cross_validate(make_pipeline(model), X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        mean_auc, std_auc = float(scores["test_score"].mean()), float(scores["test_score"].std())
        cv_results[name] = {"roc_auc": round(mean_auc, 4), "roc_auc_std": round(std_auc, 4)}
        print(f"   {name:<20} CV ROC-AUC {mean_auc:.4f} ± {std_auc:.4f}")

    best_name = max(cv_results, key=lambda k: cv_results[k]["roc_auc"])
    print(f"\n3. Selected model: {best_name}")
    pipeline = make_pipeline(candidates[best_name]).fit(X_train, y_train)

    # Validation set: calibration + tier cutoffs (never fitted on test)
    val_raw = pipeline.predict_proba(X_val)[:, 1]
    calibrator = fit_platt_calibrator(val_raw, y_val)
    tier_cutoffs = compute_tier_cutoffs(val_raw)

    # Untouched test set
    test_raw = pipeline.predict_proba(X_test)[:, 1]
    test_prob = apply_calibrator(calibrator, test_raw)
    test_auc = float(roc_auc_score(y_test, test_raw))
    auc_lo, auc_hi = bootstrap_auc_ci(y_test, test_raw)
    test_retained_ap = float(average_precision_score((y_test == 0).astype(int), 1.0 - test_raw))
    test_retained_rate = float((y_test == 0).mean())
    brier_raw = float(brier_score_loss(y_test, test_raw))
    brier_cal = float(brier_score_loss(y_test, test_prob))

    capture = {}
    for frac in CAPTURE_FRACTIONS:
        captured, lift = retained_capture(y_test, test_raw, frac)
        capture[f"lowest_{int(frac * 100)}pct"] = {"retained_captured": round(captured, 4), "lift": round(lift, 2)}

    tiers = [assign_risk_tier(s, tier_cutoffs)[0] for s in test_raw]
    tier_df = pd.DataFrame({"tier": tiers, "churn": y_test, "prob": test_prob, "spend": X_test["total_spend"].to_numpy()})
    tier_summary = (
        tier_df.groupby("tier")
        .agg(customers=("churn", "size"), actual_churn_rate=("churn", "mean"),
             avg_churn_prob=("prob", "mean"), avg_spend=("spend", "mean"))
        .reindex(TIER_ORDER)
        .round(4)
    )

    print("\n4. Untouched test set")
    print(f"   n = {len(y_test):,} ({int((y_test == 0).sum())} retained)")
    print(f"   ROC-AUC            {test_auc:.4f}  (95% CI {auc_lo:.3f}-{auc_hi:.3f})")
    print(f"   Retained PR-AUC    {test_retained_ap:.4f}  (random baseline {test_retained_rate:.4f})")
    print(f"   Brier score        raw {brier_raw:.4f} -> calibrated {brier_cal:.4f}")
    print(f"   Mean churn prob    raw {test_raw.mean():.3f} -> calibrated {test_prob.mean():.3f} (actual {y_test.mean():.3f})")
    for key, val in capture.items():
        print(f"   Retained captured in {key}: {val['retained_captured']:.1%} ({val['lift']:.2f}x lift)")
    print("\n   Risk tiers (cutoffs from validation set):")
    print(tier_summary.to_string())

    joblib.dump(pipeline, MODELS_DIR / "churn_pipeline.joblib")
    joblib.dump(calibrator, MODELS_DIR / "calibrator.joblib")

    test_export = X_test.copy()
    test_export.insert(0, "customer_unique_id", id_test)
    test_export["actual_churn"] = y_test
    test_export["risk_score"] = np.round(test_raw, 8)  # full precision keeps tier boundaries identical in the app
    test_export["churn_probability"] = np.round(test_prob, 4)
    test_export.to_csv(MODELS_DIR / "test_predictions.csv", index=False)

    metadata = {
        "cutoff": DEFAULT_CUTOFF,
        "best_model": best_name,
        "n_customers": int(len(df)),
        "base_churn_rate": round(base_churn_rate, 4),
        "cv_results": cv_results,
        "test": {
            "n": int(len(y_test)),
            "n_retained": int((y_test == 0).sum()),
            "roc_auc": round(test_auc, 4),
            "roc_auc_ci95": [round(auc_lo, 3), round(auc_hi, 3)],
            "retained_pr_auc": round(test_retained_ap, 4),
            "retained_pr_auc_baseline": round(test_retained_rate, 4),
            "brier_raw": round(brier_raw, 4),
            "brier_calibrated": round(brier_cal, 4),
            "retained_capture": capture,
        },
        "tier_cutoffs": {k: round(v, 4) for k, v in tier_cutoffs.items()},
        "tier_summary": tier_summary.reset_index().to_dict(orient="records"),
        "feature_columns": list(X.columns),
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved churn_pipeline.joblib, calibrator.joblib, metrics.json, test_predictions.csv to {MODELS_DIR}")


if __name__ == "__main__":
    main()
