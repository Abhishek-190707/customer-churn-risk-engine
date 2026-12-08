python -c "import urllib.request; from pathlib import Path; content = '''# E-Commerce Customer Churn & Risk Segmentation Engine

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://customer-churn-risk-engine.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5+-orange)
![SHAP](https://img.shields.io/badge/Explainability-TreeSHAP-green)

An end-to-end, leakage-free customer churn prediction and risk segmentation system built on the **Olist Brazilian E-Commerce** relational schema (6 normalized tables in SQLite). Instead of relying on brittle binary classification thresholds on an imbalanced dataset, the engine combines multi-CTE SQL feature engineering, 5-fold stratified model benchmarking, **TreeSHAP local/global explainability**, and **percentile-based Risk Tiers** deployed via an interactive Streamlit web application.

**Live Interactive Dashboard:** [https://customer-churn-risk-engine.streamlit.app](https://customer-churn-risk-engine.streamlit.app)

---

## Business Problem & Anti-Leakage Architecture
In non-subscription e-commerce, **97.44%** of customers do not place a repeat order within a 12-month horizon, and naive aggregations leak post-cutoff purchase signals into training features.

* **Pipeline Flow:** Olist Raw CSVs (6 Tables) -> SQLite Warehouse (`data/churn.db`) -> Multi-CTE SQL (`sql/extract_features.sql`, strict `2017-09-01` cutoff) -> 5-Fold Stratified CV (`src/train.py`) -> TreeSHAP & 4-Tier Risk Segmentation (`src/evaluate.py`) -> Live Streamlit Dashboard (`app.py`).
* **Zero-Leakage Observation Window (`2017-09-01`):** All behavioral features (recency, tenure, order cadence via `LAG()` window functions, freight ratios, review sentiment, and delivery delays) are computed strictly prior to September 1, 2017, while churn labels (`0` = Retained, `1` = Churned) observe subsequent activity.
* **Pre-Aggregated Relational CTEs:** Joins across `customers`, `orders`, `order_items`, `order_payments`, `order_reviews`, and `products` are pre-aggregated at the `order_id` level before rolling up to `customer_unique_id`, preventing Cartesian row multiplication.
* **Custom Pipeline Transformations:** `DomainFeatureEngineer` computes leak-free behavioral ratios (`orders_per_active_month`, `active_span_days`, `spend_per_item`, `is_repeat_buyer`) inside the `scikit-learn` `Pipeline` alongside rare-category grouping (`OneHotEncoder(min_frequency=25)`).

---

## Model Benchmarks & Cohort Segmentation (Untouched Test Set, n = 3,250)

### 1. 5-Fold Stratified Cross-Validation & Test Evaluation
Because the majority class (`Churned`) represents `97.44%` of the cohort, model evaluation prioritizes **ROC-AUC** and minority-class **Retained PR-AUC lift** over raw accuracy:

| Model | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC (Churned) | Status |
| :--- | :---: | :---: | :--- |
| **Random Forest** (`balanced_subsample`) | **0.5692** | **0.9794** | **Champion Model** |
| Logistic Regression (`balanced`) | 0.5679 | 0.9784 | Baseline |
| LightGBM (`class_weight=\"balanced\"`) | 0.5619 | 0.9787 | Benchmarked |
| XGBoost (`scale_pos_weight`) | 0.5504 | 0.9776 | Benchmarked |

* **Untouched Test ROC-AUC:** `0.5980`
* **Untouched Retained PR-AUC:** `0.0548` (**2.14x lift** over the `0.0256` random baseline)

### 2. Actionable 4-Tier Risk Segmentation
Rather than applying a single binary `0/1` cutoff that misallocates retention budgets, predicted churn probabilities are segmented into four operational tiers:

| Risk Tier | Probability Cutoff | Test Customers | Avg Churn Prob | Actual Churn Rate | Avg Spend (BRL) | Retention Playbook |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Critical Risk** | `>= 60.84%` (P80+) | 651 | 64.69% | **98.62%** | 269.10 | Immediate win-back voucher + personal outreach on delivery/review friction |
| **High Risk** | `54.45% - 60.83%` | 979 | 57.41% | **97.75%** | 111.54 | Targeted category replenishment reminder + free-freight threshold nudge |
| **Moderate Risk** | `49.99% - 54.44%` | 972 | 52.17% | **97.43%** | 97.18 | Automated cross-sell digest based on primary product category |
| **Low Risk** | `< 49.99%` (<P20) | 648 | 47.47% | **95.83%** | 120.39 | VIP loyalty points & early-access catalog (avoid unnecessary discounting) |

### 3. Top Global Churn Drivers (Mean |SHAP|)
1. `max_installments` (`0.01734`) - Payment installment structure strongly differentiates financing behavior.
2. `orders_per_active_month` (`0.01127`) - Engineered order velocity metric capturing early repeat momentum.
3. `recency_days` (`0.01072`) - Days elapsed since last delivered order prior to cutoff.
4. `tenure_days` (`0.00857`) - Customer lifespan from first purchase to cutoff.
5. `avg_product_weight_g` (`0.00567`) - Product profile and shipping logistics proxy.

---

## Repository Structure

* `app.py` - Interactive 3-tab Streamlit dashboard & What-If simulator
* `requirements.txt` - Production Python dependencies
* `sql/extract_features.sql` - Multi-CTE leakage-free SQL feature extraction query
* `src/setup_db.py` - Olist CSV ingestion & indexing into SQLite
* `src/data_loader.py` - SQL query execution & DataFrame loader
* `src/train.py` - Feature engineering, 5-fold CV benchmarking & artifact export
* `src/evaluate.py` - TreeSHAP explainability & 4-tier risk segmentation logic
* `models/churn_pipeline.joblib` - Serialized Champion Random Forest sklearn Pipeline
* `models/metrics.json` - CV scores, test metrics, and quantile cutoffs
* `models/test_predictions.csv` - Out-of-sample test cohort predictions
* `notebooks/01_eda.ipynb` - Exploratory data analysis & cohort validation

---

## Local Setup & Execution

1. Clone the repository: `git clone [https://github.com/Abhishek-190707/customer-churn-risk-engine.git](https://github.com/Abhishek-190707/customer-churn-risk-engine.git) && cd customer-churn-risk-engine`
2. Create and activate virtual environment: `python -m venv .venv` then `.venv\\Scripts\\activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Launch the dashboard: `streamlit run app.py`
'''; Path('README.md').write_text(content, encoding='utf-8'); print('README.md written successfully:', Path('README.md').stat().st_size, 'bytes')"