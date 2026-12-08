import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.data_loader import PROJECT_ROOT, load_churn_dataset

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates leak-free behavioral interaction features inside the sklearn Pipeline."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["active_span_days"] = (X["tenure_days"] - X["recency_days"]).clip(lower=0)
        X["is_repeat_buyer"] = (X["total_orders"] > 1).astype(int)
        X["spend_per_item"] = X["total_spend"] / X["avg_items_per_order"].replace(0, 1)
        X["orders_per_active_month"] = X["total_orders"] / np.maximum(X["tenure_days"] / 30.0, 1.0)
        return X


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Builds a ColumnTransformer handling structural NULLs and rare categories."""
    gap_col = ["avg_days_between_orders"]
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
            (
                "ohe",
                OneHotEncoder(
                    min_frequency=25,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("gap", gap_pipeline, gap_col),
            ("num", num_pipeline, standard_num_cols),
            ("cat", cat_pipeline, categorical_cols),
        ]
    )


def find_best_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, float]:
    """Finds the probability threshold maximizing F1 on the minority Retained (0) class."""
    retained_true = (y_true == 0).astype(int)
    retained_proba = 1.0 - y_proba
    precisions, recalls, thresholds = precision_recall_curve(retained_true, retained_proba)

    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.clip(
        precisions[:-1] + recalls[:-1], 1e-8, None
    )
    best_idx = int(np.argmax(f1_scores))
    best_churn_threshold = float(1.0 - thresholds[best_idx])
    return best_churn_threshold, float(f1_scores[best_idx])


def main() -> None:
    print("1. Loading enriched 6-table dataset from SQLite...")
    df = load_churn_dataset()

    target_col = "churn"
    id_col = "customer_unique_id"
    categorical_cols = ["customer_state", "primary_payment_type", "primary_category"]

    X = df.drop(columns=[target_col, id_col]).copy()
    for col in categorical_cols:
        X[col] = X[col].astype(str)

    y = df[target_col].to_numpy(dtype=int)
    ids = df[id_col].to_numpy(dtype=str)

    # Stratified 70% Train / 15% Val / 15% Test split
    X_train, X_temp, y_train, y_temp, id_train, id_temp = train_test_split(
        X, y, ids, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test, id_val, id_test = train_test_split(
        X_temp, y_temp, id_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    print(f"Split sizes -> Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    sample_eng = DomainFeatureEngineer().fit_transform(X_train)
    numeric_cols = [c for c in sample_eng.columns if c not in categorical_cols]

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos = neg_count / pos_count

    candidates = {
        "LogisticRegression": LogisticRegression(
            C=0.2, class_weight="balanced", max_iter=1000, random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            random_state=42,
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
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=250,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.03,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc_churn": "average_precision",
    }

    print("\n2. Running 5-Fold Stratified Cross-Validation...")
    cv_results = {}
    for name, clf in candidates.items():
        pipe = Pipeline(
            steps=[
                ("feat_eng", DomainFeatureEngineer()),
                ("prep", build_preprocessor(numeric_cols, categorical_cols)),
                ("model", clf),
            ]
        )
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        mean_roc = float(scores["test_roc_auc"].mean())
        mean_pr = float(scores["test_pr_auc_churn"].mean())
        cv_results[name] = {"roc_auc": round(mean_roc, 4), "pr_auc": round(mean_pr, 4)}
        print(f"   {name:<20} | CV ROC-AUC: {mean_roc:.4f} | CV PR-AUC: {mean_pr:.4f}")

    best_model_name = max(cv_results, key=lambda k: cv_results[k]["roc_auc"])
    print(f"\n3. Selected Best Model: {best_model_name}")

    best_pipeline = Pipeline(
        steps=[
            ("feat_eng", DomainFeatureEngineer()),
            ("prep", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", candidates[best_model_name]),
        ]
    )
    best_pipeline.fit(X_train, y_train)

    val_proba = best_pipeline.predict_proba(X_val)[:, 1]
    opt_threshold, val_retained_f1 = find_best_threshold(y_val, val_proba)
    print(f"   Optimal Churn Threshold (tuned on Val): {opt_threshold:.4f} (Retained F1: {val_retained_f1:.4f})")

    test_proba = best_pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_proba >= opt_threshold).astype(int)

    test_roc = float(roc_auc_score(y_test, test_proba))
    test_pr_churn = float(average_precision_score(y_test, test_proba))
    test_pr_retained = float(average_precision_score((y_test == 0).astype(int), 1.0 - test_proba))
    cm = confusion_matrix(y_test, test_preds).tolist()

    print("\n4. Untouched Test Set Evaluation:")
    print(f"   Test ROC-AUC           : {test_roc:.4f}")
    print(f"   Test PR-AUC (Churned)  : {test_pr_churn:.4f} (baseline: 0.9744)")
    print(f"   Test PR-AUC (Retained) : {test_pr_retained:.4f} (baseline: 0.0256 -> {test_pr_retained / 0.0256:.2f}x lift)")
    print("   Confusion Matrix [ [TN, FP], [FN, TP] ]:", cm)
    print(classification_report(y_test, test_preds, target_names=["Retained (0)", "Churned (1)"]))

    joblib.dump(best_pipeline, MODELS_DIR / "churn_pipeline.joblib")

    test_export = X_test.copy()
    test_export.insert(0, "customer_unique_id", id_test)
    test_export["actual_churn"] = y_test
    test_export["churn_probability"] = np.round(test_proba, 4)
    test_export.to_csv(MODELS_DIR / "test_predictions.csv", index=False)

    metadata = {
        "best_model": best_model_name,
        "optimal_threshold": round(opt_threshold, 4),
        "cv_results": cv_results,
        "test_roc_auc": round(test_roc, 4),
        "test_pr_auc_churn": round(test_pr_churn, 4),
        "test_pr_auc_retained": round(test_pr_retained, 4),
        "confusion_matrix": cm,
        "feature_columns": list(X.columns),
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved pipeline, metrics.json, and test_predictions.csv to {MODELS_DIR}")


if __name__ == "__main__":
    main()