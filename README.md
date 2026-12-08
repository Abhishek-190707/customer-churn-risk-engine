# E-Commerce Customer Churn & Risk Segmentation Engine

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://customer-churn-risk-engine.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-SQL%20feature%20store-003B57?logo=sqlite&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-TreeSHAP-2E8B57)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

> Predicts which Olist e-commerce customers will **never buy again**, ranks them into four risk tiers, and explains each prediction with SHAP, all served through an interactive Streamlit dashboard.

**[Live demo](https://customer-churn-risk-engine.streamlit.app)** · [How churn is defined](#how-churn-is-defined) · [Results](#results-at-a-glance) · [Quick start](#quick-start)

![Dashboard overview](assets/dashboard_overview.png)

---

## Why this project

Olist is a Brazilian marketplace where **97.4% of customers never place a second order**. A model that simply predicts "churn" for everyone is 97% accurate and completely useless. The real business question is:

> *With a limited retention budget, which customers should we target, and why are they at risk?*

This project answers that end to end: a relational SQL feature pipeline, an imbalance-aware model benchmark, percentile-based risk tiers instead of a single 0/1 cutoff, and per-customer SHAP reason codes.

## Results at a glance

Evaluated on a held-out test set of **3,250 customers (83 of whom returned)**.

| What we measured | Result | What it means |
| :--- | :---: | :--- |
| Test ROC-AUC (Random Forest) | **0.598** | Modest signal: repeat purchase is very hard to predict from one or two past orders |
| Returning customers in the model's **lowest-risk 10%** | **16.9%** | **1.69× better** than random targeting |
| Returning customers in the model's **lowest-risk 20%** | **32.5%** | **1.63× better** than random targeting |
| Returning customers in the model's **lowest-risk 50%** | **62.7%** | **1.25× better** than random targeting |

**Takeaway:** the model can't single out individual returners with confidence, but it **ranks** customers usefully. Prioritizing the lowest-risk fifth finds about 1.6× as many future repeat buyers as picking customers at random.

<details>
<summary><b>Model benchmark: 5-fold stratified cross-validation on the training set</b></summary>

| Model | CV ROC-AUC | Imbalance handling |
| :--- | :---: | :--- |
| **Random Forest** (selected) | **0.569** | `class_weight="balanced_subsample"` |
| Logistic Regression | 0.568 | `class_weight="balanced"` |
| LightGBM | 0.562 | `class_weight="balanced"` |
| XGBoost | 0.550 | `scale_pos_weight` |

All four models land within 0.02 AUC of each other, a sign that the limit is the **information in the features**, not the choice of algorithm.

</details>

## How churn is defined

```mermaid
flowchart LR
    A["<b>Observation window</b><br/>Sep 2016 → Aug 2017<br/>features from delivered orders"] --> B(["<b>Cutoff</b><br/>2017-09-01"])
    B --> C["<b>Outcome window</b><br/>Sep 2017 → Aug 2018<br/>did the customer order again?"]
    C -->|no further order| D["churn = 1"]
    C -->|ordered again| E["churn = 0 (retained)"]
```

* **Unit of analysis:** `customer_unique_id`. Olist issues a new `customer_id` for every order, so the unique ID is the only way to follow one person.
* **Cohort:** 21,665 customers with at least one delivered order before the cutoff.
* **Label:** `churn = 1` if the customer places **no** delivered order between the cutoff and the end of the data (about 12 months).

## Architecture

```mermaid
flowchart TD
    A["Olist CSVs<br/>6 tables"] -->|src/setup_db.py| B[("SQLite<br/>data/churn.db")]
    B -->|"sql/extract_features.sql<br/>multi-CTE + window functions"| C["Customer feature table<br/>1 row per customer"]
    C -->|"src/train.py<br/>5-fold CV benchmark"| D["sklearn Pipeline<br/>churn_pipeline.joblib"]
    D -->|"src/evaluate.py<br/>TreeSHAP + tier cutoffs"| E["metrics.json<br/>test_predictions.csv"]
    D --> F["Streamlit app<br/>app.py"]
    E --> F
```

**Feature engineering highlights**

* **SQL (`sql/extract_features.sql`)**: payments, items, products and reviews are pre-aggregated per `order_id` before rolling up to the customer, which avoids join fan-out. Order cadence comes from a `LAG()` window function.
* **Features:** recency, tenure, order count, spend, freight ratio, installments, voucher use, product weight and photos, review score, bad and written reviews, delivery delay, and late deliveries.
* **In-pipeline (`DomainFeatureEngineer`)**: `active_span_days`, `orders_per_active_month`, `spend_per_item`, `is_repeat_buyer`. Rare categories are grouped with `OneHotEncoder(min_frequency=25)`.

## Risk tiers

Instead of one 0/1 threshold, customers are bucketed by percentile of predicted risk. Each tier maps to a retention playbook:

| Tier | Risk percentile | Test customers | Actual churn rate | Suggested playbook |
| :--- | :---: | :---: | :---: | :--- |
| 🔴 **Critical** | top 20% | 651 | 98.6% | Win-back voucher + outreach on delivery or review friction |
| 🟠 **High** | 50th–80th | 979 | 97.8% | Category replenishment reminder + free-freight nudge |
| 🟡 **Moderate** | 20th–50th | 972 | 97.4% | Automated cross-sell digest |
| 🟢 **Low** | bottom 20% | 648 | 95.8% | Loyalty perks; avoid unnecessary discounts |

Churn falls steadily from the Critical tier to the Low tier. Because the overall base rate is so high, every tier is still mostly churners; the tiers are for **prioritizing** spend, not for certainty.

## The dashboard

| Global churn drivers (mean \|SHAP\|) | Per-customer reason codes |
| :---: | :---: |
| ![Top 10 global churn drivers](assets/dashboard_overview_graph.png) | ![Customer inspector with SHAP drivers](assets/shap_drivers.png) |

**What-if simulator:** adjust recency, reviews, delivery delay, installments and spend to see how the risk score and tier respond in real time.

![What-if retention simulator](assets/what_if_simulator.png)

The strongest global drivers are **payment installments**, **order velocity** (`orders_per_active_month`), **recency** and **tenure**.

## Quick start

Requires Python 3.11+ (developed on 3.12, Windows 11).

```bash
git clone https://github.com/Abhishek-190707/customer-churn-risk-engine.git
cd customer-churn-risk-engine

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**Just run the dashboard.** The trained model is already in `models/`:

```bash
streamlit run app.py
```

**Rebuild everything from raw data.** The database path defaults to `sqlite:///data/churn.db`; set `DATABASE_URL` in a `.env` file to change it.

```bash
python src/setup_db.py        # download the Olist CSVs (~65 MB) and build data/churn.db
python -m src.train           # 5-fold CV benchmark, then train and save the selected model
python -m src.evaluate        # SHAP drivers + tier cutoffs written to models/metrics.json
streamlit run app.py
```

## Project structure

```text
customer-churn-risk-engine/
├── app.py                      # Streamlit dashboard: tiers, SHAP inspector, what-if simulator
├── sql/
│   └── extract_features.sql    # Multi-CTE feature extraction and churn labelling
├── src/
│   ├── setup_db.py             # Download Olist CSVs, load SQLite, create indexes
│   ├── data_loader.py          # Run the SQL and return a DataFrame
│   ├── train.py                # Feature pipeline, CV benchmark, model export
│   └── evaluate.py             # TreeSHAP explanations and risk-tier logic
├── models/
│   ├── churn_pipeline.joblib   # Trained sklearn Pipeline (committed for Streamlit Cloud)
│   ├── metrics.json            # CV scores, test metrics, tier cutoffs
│   └── test_predictions.csv    # Held-out predictions used by the dashboard
├── notebooks/
│   └── 01_eda.ipynb            # Exploratory data analysis
├── assets/                     # README screenshots
└── requirements.txt
```

## Limitations & next steps

Being upfront about what this model can and can't do:

* **Weak predictive signal.** With a 2.6% repeat rate and mostly one-order histories, ROC-AUC is about 0.60. The test set has only 83 returners, so test metrics are noisy (bootstrap 95% CI for AUC ≈ 0.53–0.66).
* **Scores are not calibrated probabilities.** Class reweighting pulls the scores toward 50% (mean ≈ 0.55 against a true churn rate of 97%). Use them to **rank** customers. *Next:* wrap the model in `CalibratedClassifierCV`.
* **Minor post-cutoff information.** About 6–7% of observation-window orders were delivered, or reviewed, after the cutoff, so delivery-delay and review features can include post-cutoff dates. *Next:* null out post-cutoff delivery and review dates in the SQL.
* **"Primary" category and payment type** are currently chosen with `MAX()`, which picks alphabetically. *Next:* pick the most frequent value with `ROW_NUMBER()`.
* **Ideas to improve signal:** a shorter, more actionable target (repeat purchase within 90 or 180 days), category-level repurchase rates, seller-quality features, and multiple rolling cutoffs to enlarge the training set.

## Data

[Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): about 100k orders from 2016–2018, published by Olist under CC BY-NC-SA 4.0. Downloaded automatically by `src/setup_db.py`.
