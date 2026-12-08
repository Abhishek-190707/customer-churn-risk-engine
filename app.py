import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import PROJECT_ROOT
from src.evaluate import (
    assign_risk_tier,
    compute_shap_explanations,
    compute_tier_cutoffs,
    get_top_drivers,
)
from src.train import DomainFeatureEngineer  # noqa: F401

MODELS_DIR = PROJECT_ROOT / "models"

st.set_page_config(
    page_title="Customer Churn & Risk Segmentation Engine",
    page_icon="📉",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load(MODELS_DIR / "churn_pipeline.joblib")
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    test_df = pd.read_csv(MODELS_DIR / "test_predictions.csv")
    cutoffs = metrics.get("tier_cutoffs") or compute_tier_cutoffs(
        test_df["churn_probability"].to_numpy()
    )
    return pipeline, metrics, test_df, cutoffs


pipeline, metrics, test_df, cutoffs = load_artifacts()
feature_cols = metrics["feature_columns"]

# Assign risk tier to every test customer
tier_info = test_df["churn_probability"].apply(lambda p: assign_risk_tier(p, cutoffs))
test_df["risk_tier"] = [t[0] for t in tier_info]
test_df["recommended_action"] = [t[1] for t in tier_info]

st.title("📉 E-Commerce Customer Churn & Risk Segmentation Engine")
st.caption(
    "End-to-end relational SQLite feature pipeline (Olist 6-table schema) • "
    "Imbalance-aware ML • TreeSHAP local & global reason codes"
)

# Top KPI Strip
col1, col2, col3, col4 = st.columns(4)
col1.metric("Selected Champion Model", metrics["best_model"])
col2.metric("Test ROC-AUC", f"{metrics['test_roc_auc']:.4f}")
col3.metric(
    "Retained PR-AUC Lift",
    f"{metrics['test_pr_auc_retained']:.4f}",
    delta=f"{metrics['test_pr_auc_retained'] / 0.0256:.2f}x over baseline",
)
col4.metric("Critical Risk Cutoff (P80)", f"{cutoffs['p80']:.1%}")

tab1, tab2, tab3 = st.tabs(
    [
        "📊 Cohort Risk Segmentation & Model Benchmark",
        "🔍 Customer Inspector & SHAP Reason Codes",
        "🎛️ What-If Retention Simulator",
    ]
)

# --- TAB 1: COHORT OVERVIEW ---
with tab1:
    left, right = st.columns([1.1, 1])

    with left:
        st.subheader("Test Cohort Distribution Across Risk Tiers (n = 3,250)")
        tier_order = [
            "Critical Risk",
            "High Risk",
            "Moderate Risk",
            "Low Risk (Likely Repeat)",
        ]
        tier_summary = (
            test_df.groupby("risk_tier")
            .agg(
                customers=("customer_unique_id", "count"),
                avg_churn_prob=("churn_probability", "mean"),
                actual_churn_rate=("actual_churn", "mean"),
                avg_spend=("total_spend", "mean"),
            )
            .reindex(tier_order)
            .reset_index()
        )
        tier_summary["avg_churn_prob"] = (tier_summary["avg_churn_prob"] * 100).round(2)
        tier_summary["actual_churn_rate"] = (tier_summary["actual_churn_rate"] * 100).round(2)
        tier_summary["avg_spend"] = tier_summary["avg_spend"].round(2)
        st.dataframe(tier_summary, use_container_width=True, hide_index=True)

    with right:
        st.subheader("5-Fold Stratified CV Model Comparison")
        cv_df = (
            pd.DataFrame(metrics["cv_results"])
            .T.reset_index()
            .rename(columns={"index": "Model", "roc_auc": "CV ROC-AUC", "pr_auc": "CV PR-AUC (Churned)"})
        )
        st.dataframe(cv_df, use_container_width=True, hide_index=True)

        st.info(
            "**Why Risk Tiers Instead of a Single Binary Cutoff?** "
            "With a 97.44% base churn rate, a single threshold collapses retention budgets. "
            "Percentile-based tiers isolate the top 20% Critical Risk segment for high-touch outreach "
            "while avoiding unnecessary discounts on Low Risk repeat buyers."
        )

    st.subheader("Global Feature Importance (Mean |SHAP| on 250 Test Customers)")
    with st.spinner("Computing TreeSHAP global drivers..."):
        shap_sample, trans_sample = compute_shap_explanations(
            pipeline, test_df[feature_cols].head(250)
        )
        mean_shap = (
            pd.Series(np.abs(shap_sample).mean(axis=0), index=trans_sample.columns)
            .sort_values(ascending=True)
            .tail(10)
        )
        fig, ax = plt.subplots(figsize=(9, 4))
        mean_shap.plot(kind="barh", ax=ax, color="#2b6cb0")
        ax.set_xlabel("Mean |SHAP Value| (Impact on Churn Probability)")
        ax.set_title("Top 10 Global Churn Drivers")
        plt.tight_layout()
        st.pyplot(fig)

# --- TAB 2: INDIVIDUAL CUSTOMER SHAP INSPECTOR ---
with tab2:
    st.subheader("Inspect Individual Customer Risk & Local SHAP Drivers")
    selected_tier = st.selectbox(
        "Filter by Risk Tier",
        ["All Tiers", "Critical Risk", "High Risk", "Moderate Risk", "Low Risk (Likely Repeat)"],
    )
    filtered_df = (
        test_df if selected_tier == "All Tiers" else test_df[test_df["risk_tier"] == selected_tier]
    )

    selected_id = st.selectbox(
        "Select Customer ID",
        filtered_df["customer_unique_id"].head(200).tolist(),
    )
    cust_row = filtered_df[filtered_df["customer_unique_id"] == selected_id].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Churn Probability", f"{cust_row['churn_probability']:.2%}")
    c2.metric("Assigned Risk Tier", cust_row["risk_tier"])
    c3.metric("Actual 12-Month Outcome", "Churned" if cust_row["actual_churn"] == 1 else "Retained")

    st.success(f"**Recommended Retention Playbook:** {cust_row['recommended_action']}")

    cust_X = pd.DataFrame([cust_row[feature_cols]])
    cust_shap, cust_trans = compute_shap_explanations(pipeline, cust_X)
    drivers = get_top_drivers(cust_shap[0], list(cust_trans.columns), top_k=5)

    st.markdown("**Top 5 Local SHAP Drivers for This Customer:**")
    for d in drivers:
        st.markdown(f"- `{d}`")

    with st.expander("View Raw Customer Feature Profile"):
        st.dataframe(cust_X.T.rename(columns={cust_X.index[0]: "Value"}), use_container_width=True)

# --- TAB 3: WHAT-IF SIMULATOR ---
with tab3:
    st.subheader("Simulate Retention Interventions in Real Time")
    st.write("Adjust customer attributes below to test how friction or loyalty changes churn risk:")

    baseline_row = test_df[feature_cols].iloc[0].copy()

    s1, s2, s3 = st.columns(3)
    with s1:
        recency = st.slider("Recency (Days Since Last Order)", 1.0, 365.0, 90.0)
        tenure = st.slider("Tenure (Days Since First Order)", float(recency), 400.0, max(float(recency), 110.0))
        total_orders = st.slider("Total Historical Orders", 1, 6, 1)
    with s2:
        review_score = st.slider("Average Review Score (1–5)", 1.0, 5.0, 4.0, step=0.5)
        delivery_delay = st.slider("Avg Delivery Delay (Days, negative = early)", -30.0, 30.0, -10.0)
        max_installments = st.slider("Max Payment Installments", 1, 24, 3)
    with s3:
        total_spend = st.number_input("Total Spend (BRL)", min_value=10.0, max_value=5000.0, value=140.0)
        payment_type = st.selectbox(
            "Primary Payment Type",
            ["credit_card", "boleto", "voucher", "debit_card"],
        )
        state = st.selectbox("Customer State", sorted(test_df["customer_state"].unique().tolist()))

    sim_row = baseline_row.copy()
    sim_row["recency_days"] = recency
    sim_row["tenure_days"] = tenure
    sim_row["total_orders"] = total_orders
    sim_row["avg_review_score"] = review_score
    sim_row["bad_review_count"] = 1 if review_score <= 2.0 else 0
    sim_row["avg_delivery_delay_days"] = delivery_delay
    sim_row["late_delivery_count"] = 1 if delivery_delay > 0 else 0
    sim_row["max_installments"] = max_installments
    sim_row["total_spend"] = total_spend
    sim_row["avg_order_value"] = total_spend / total_orders
    sim_row["primary_payment_type"] = payment_type
    sim_row["customer_state"] = state
    sim_row["avg_days_between_orders"] = np.nan if total_orders == 1 else (tenure - recency) / (total_orders - 1)

    sim_df = pd.DataFrame([sim_row])
    sim_prob = float(pipeline.predict_proba(sim_df)[0, 1])
    sim_tier, sim_action = assign_risk_tier(sim_prob, cutoffs)
    sim_shap, sim_trans = compute_shap_explanations(pipeline, sim_df)
    sim_drivers = get_top_drivers(sim_shap[0], list(sim_trans.columns), top_k=3)

    st.divider()
    r1, r2 = st.columns(2)
    r1.metric("Simulated Churn Probability", f"{sim_prob:.2%}")
    r2.metric("Simulated Risk Tier", sim_tier)
    st.info(f"**Playbook:** {sim_action}")
    for d in sim_drivers:
        st.markdown(f"- `{d}`")