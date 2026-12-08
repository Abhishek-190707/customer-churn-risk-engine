import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import PROJECT_ROOT
from src.evaluate import compute_shap_explanations, get_explainer
from src.features import DomainFeatureEngineer, apply_calibrator  # noqa: F401  (needed to unpickle)
from src.risk_tiers import TIER_ORDER, assign_risk_tier

MODELS_DIR = PROJECT_ROOT / "models"
GLOBAL_SHAP_SAMPLE = 500

FEATURE_LABELS = {
    "max_installments": "Max payment installments",
    "recency_days": "Days since last order",
    "tenure_days": "Days since first order",
    "orders_per_active_month": "Orders per active month",
    "active_span_days": "Days between first and last order",
    "avg_review_score": "Average review score",
    "bad_review_count": "Bad reviews (1-2 stars)",
    "has_written_review": "Wrote a review comment",
    "total_freight": "Total freight paid",
    "freight_ratio": "Freight as share of spend",
    "total_spend": "Total spend",
    "avg_order_value": "Average order value",
    "spend_per_item": "Spend per item",
    "avg_items_per_order": "Items per order",
    "avg_delivery_delay_days": "Avg delivery delay (days)",
    "late_delivery_count": "Late deliveries",
    "open_orders_at_cutoff": "Orders not yet delivered",
    "avg_product_weight_g": "Avg product weight (g)",
    "avg_product_photos": "Avg product photos",
    "total_orders": "Total orders",
    "total_sellers_used": "Distinct sellers used",
    "is_repeat_buyer": "Repeat buyer",
    "used_voucher": "Used a voucher",
    "avg_days_between_orders": "Avg days between orders",
}


def pretty(feature: str) -> str:
    """Readable label for a (possibly one-hot encoded) feature name."""
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    for prefix, label in (
        ("customer_state_", "State"),
        ("primary_payment_type_", "Payment"),
        ("primary_category_", "Category"),
    ):
        if feature.startswith(prefix):
            return f"{label}: {feature[len(prefix):].replace('_', ' ')}"
    return feature.replace("_", " ").capitalize()


def driver_lines(shap_row: np.ndarray, feature_names: list[str], top_k: int) -> list[str]:
    top = np.argsort(np.abs(shap_row))[::-1][:top_k]
    return [
        f"{'🔺' if shap_row[i] > 0 else '🔻'} **{pretty(feature_names[i])}** "
        f"({'raises' if shap_row[i] > 0 else 'lowers'} risk, {shap_row[i]:+.3f})"
        for i in top
    ]


st.set_page_config(page_title="Customer Churn & Risk Segmentation Engine", page_icon="📉", layout="wide")


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load(MODELS_DIR / "churn_pipeline.joblib")
    calibrator = joblib.load(MODELS_DIR / "calibrator.joblib")
    with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    test_df = pd.read_csv(MODELS_DIR / "test_predictions.csv")
    explainer = get_explainer(pipeline, test_df[metrics["feature_columns"]].head(200))
    return pipeline, calibrator, metrics, test_df, explainer


@st.cache_data
def global_shap(_pipeline, _explainer, X: pd.DataFrame) -> pd.Series:
    shap_vals, trans = compute_shap_explanations(_pipeline, X, _explainer)
    return pd.Series(np.abs(shap_vals).mean(axis=0), index=trans.columns)


pipeline, calibrator, metrics, test_df, explainer = load_artifacts()
feature_cols = metrics["feature_columns"]
cutoffs = metrics["tier_cutoffs"]
test_metrics = metrics["test"]
capture20 = test_metrics["retained_capture"]["lowest_20pct"]

tier_info = test_df["risk_score"].apply(lambda s: assign_risk_tier(s, cutoffs))
test_df["risk_tier"] = [t[0] for t in tier_info]
test_df["recommended_action"] = [t[1] for t in tier_info]

st.title("📉 E-Commerce Customer Churn & Risk Segmentation Engine")
st.caption(
    "Point-in-time SQLite feature pipeline (Olist 6-table schema) • Imbalance-aware ML • "
    "Calibrated churn probabilities • TreeSHAP reason codes"
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Selected model", metrics["best_model"])
lo, hi = test_metrics["roc_auc_ci95"]
col2.metric("Test ROC-AUC", f"{test_metrics['roc_auc']:.3f}", help=f"95% bootstrap CI {lo:.3f}–{hi:.3f}")
col3.metric(
    "Returners in safest 20%",
    f"{capture20['retained_captured']:.1%}",
    delta=f"{capture20['lift']:.2f}x vs random",
)
col4.metric("Base churn rate", f"{metrics['base_churn_rate']:.1%}")

tab1, tab2, tab3 = st.tabs(
    ["📊 Risk Tiers & Model Benchmark", "🔍 Customer Inspector", "🎛️ What-If Simulator"]
)

# --- TAB 1: COHORT OVERVIEW ---
with tab1:
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader(f"Test cohort by risk tier (n = {len(test_df):,})")
        tier_summary = (
            test_df.groupby("risk_tier")
            .agg(
                customers=("customer_unique_id", "count"),
                predicted_churn=("churn_probability", "mean"),
                actual_churn=("actual_churn", "mean"),
                avg_spend=("total_spend", "mean"),
            )
            .reindex(TIER_ORDER)
            .reset_index()
        )
        st.dataframe(
            tier_summary,
            hide_index=True,
            column_config={
                "risk_tier": "Risk tier",
                "customers": "Customers",
                "predicted_churn": st.column_config.NumberColumn("Predicted churn", format="percent"),
                "actual_churn": st.column_config.NumberColumn("Actual churn", format="percent"),
                "avg_spend": st.column_config.NumberColumn("Avg spend (BRL)", format="%.2f"),
            },
        )
        st.caption("Tier cutoffs are percentiles of the validation-set risk score; probabilities are Platt-calibrated.")

    with right:
        st.subheader("5-fold CV model comparison")
        cv_df = pd.DataFrame(metrics["cv_results"]).T.reset_index()
        cv_df.columns = ["Model", "CV ROC-AUC", "± std"]
        st.dataframe(cv_df.sort_values("CV ROC-AUC", ascending=False), hide_index=True)
        st.info(
            f"**Why tiers instead of a yes/no prediction?** {metrics['base_churn_rate']:.1%} of customers never "
            "return, so almost everyone is 'churn'. The model is most useful for **ranking**: spend high-touch "
            "retention on the Critical tier and avoid discounting the Low-risk customers most likely to come back."
        )

    st.subheader(f"Global churn drivers (mean |SHAP| on {GLOBAL_SHAP_SAMPLE} test customers)")
    mean_shap = global_shap(pipeline, explainer, test_df[feature_cols].head(GLOBAL_SHAP_SAMPLE))
    top10 = mean_shap.sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh([pretty(f) for f in top10.index], top10.values, color="#2b6cb0")
    ax.set_xlabel("Mean |SHAP value| (impact on model risk score)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)

# --- TAB 2: INDIVIDUAL CUSTOMER INSPECTOR ---
with tab2:
    st.subheader("Inspect one customer's risk and the reasons behind it")
    selected_tier = st.selectbox("Filter by risk tier", ["All tiers", *TIER_ORDER])
    filtered_df = test_df if selected_tier == "All tiers" else test_df[test_df["risk_tier"] == selected_tier]
    selected_id = st.selectbox("Customer ID", filtered_df["customer_unique_id"].head(200).tolist())
    cust_row = filtered_df[filtered_df["customer_unique_id"] == selected_id].iloc[0]
    risk_pct = (test_df["risk_score"] < cust_row["risk_score"]).mean()

    c1, c2, c3 = st.columns(3)
    c1.metric("Churn probability", f"{cust_row['churn_probability']:.1%}", help=f"Riskier than {risk_pct:.0%} of customers")
    c2.metric("Risk tier", cust_row["risk_tier"])
    c3.metric(
        "Actual outcome (Sep 2017 – Aug 2018)",
        "Churned" if cust_row["actual_churn"] == 1 else "Returned",
    )
    st.success(f"**Recommended playbook:** {cust_row['recommended_action']}")

    cust_X = pd.DataFrame([cust_row[feature_cols]])
    cust_shap, cust_trans = compute_shap_explanations(pipeline, cust_X, explainer)
    st.markdown("**Top 5 reasons for this customer's risk score:**")
    for line in driver_lines(cust_shap[0], list(cust_trans.columns), top_k=5):
        st.markdown(f"- {line}")

    with st.expander("Raw feature profile"):
        profile = cust_X.T.rename(columns={cust_X.index[0]: "Value"})
        profile.index = [pretty(i) for i in profile.index]
        st.dataframe(profile.astype(str))

# --- TAB 3: WHAT-IF SIMULATOR ---
with tab3:
    st.subheader("Simulate a customer profile")
    st.write("Start from a typical customer and change their history to see how churn risk responds.")

    numeric_feats = [c for c in feature_cols if pd.api.types.is_numeric_dtype(test_df[c])]
    baseline = test_df[numeric_feats].median().astype(object)
    for c in feature_cols:
        if c not in numeric_feats:
            baseline[c] = test_df[c].mode().iloc[0]

    s1, s2, s3 = st.columns(3)
    with s1:
        recency = st.slider("Days since last order", 1.0, 365.0, 90.0)
        tenure = st.slider("Days since first order", float(recency), 400.0, max(float(recency), 110.0))
        total_orders = st.slider("Total orders", 1, 6, 1)
    with s2:
        review_score = st.slider("Average review score (1–5)", 1.0, 5.0, 4.0, step=0.5)
        delivery_delay = st.slider("Avg delivery delay (days, negative = early)", -30.0, 30.0, -10.0)
        max_installments = st.slider("Max payment installments", 1, 24, 3)
    with s3:
        total_spend = st.number_input("Total spend (BRL)", min_value=10.0, max_value=5000.0, value=140.0)
        payment_type = st.selectbox("Primary payment type", ["credit_card", "boleto", "voucher", "debit_card"])
        state = st.selectbox("Customer state", sorted(test_df["customer_state"].unique().tolist()))

    sim = baseline.copy()
    sim["recency_days"] = recency
    sim["tenure_days"] = tenure
    sim["total_orders"] = total_orders
    sim["total_sellers_used"] = total_orders
    sim["avg_days_between_orders"] = np.nan if total_orders == 1 else (tenure - recency) / (total_orders - 1)
    sim["avg_review_score"] = review_score
    sim["bad_review_count"] = total_orders if review_score <= 2.0 else 0
    sim["avg_delivery_delay_days"] = delivery_delay
    sim["late_delivery_count"] = total_orders if delivery_delay > 0 else 0
    sim["open_orders_at_cutoff"] = 0
    sim["max_installments"] = max_installments
    sim["total_spend"] = total_spend
    sim["avg_order_value"] = total_spend / total_orders
    sim["total_freight"] = total_spend * baseline["freight_ratio"]
    sim["primary_payment_type"] = payment_type
    sim["used_voucher"] = int(payment_type == "voucher")
    sim["customer_state"] = state

    sim_df = pd.DataFrame([sim[feature_cols]])
    sim_score = float(pipeline.predict_proba(sim_df)[0, 1])
    sim_prob = float(apply_calibrator(calibrator, np.array([sim_score]))[0])
    sim_tier, sim_action = assign_risk_tier(sim_score, cutoffs)
    sim_shap, sim_trans = compute_shap_explanations(pipeline, sim_df, explainer)

    st.divider()
    r1, r2 = st.columns(2)
    r1.metric("Simulated churn probability", f"{sim_prob:.1%}")
    r2.metric("Simulated risk tier", sim_tier)
    st.info(f"**Playbook:** {sim_action}")
    for line in driver_lines(sim_shap[0], list(sim_trans.columns), top_k=3):
        st.markdown(f"- {line}")
