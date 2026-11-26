# TrendPulse Dashboard Audit & Proposed Structure

## Executive Summary
This document provides a thorough audit of the existing **TrendPulse** dashboard (`app.py`), analyzing its underlying framework, data lineage, calculation pipelines, visual components, hardcoded values, and alignment with project objectives. It also proposes an upgraded, 8-section dashboard architecture designed for real-time social signal analysis, e-commerce trend detection, and demand forecasting.

---

## 1. Audit Findings

### 1.1. Framework Used
* **Primary Dashboard Framework**: **Streamlit** (v1.64.0).
* **Visualization Engines**: **Plotly Express** & **Plotly Graph Objects** (v7.1.0).
* **Data Processing & ML Stack**: **Pandas**, **NumPy**, **Scikit-Learn**, **Joblib**, **VADER Sentiment**.

### 1.2. Implementation Files
* **Dashboard Entrypoint**: [app.py](file:///c:/Users/rprav/OneDrive/Desktop/TrendPulse/app.py) (301 lines).
* **Underlying Processing Scripts**:
  * `src/clean_data.py` (Stage 2 Data Cleaning)
  * `src/nlp_sentiment.py` (Stage 3 VADER NLP Engine)
  * `src/extract_signals.py` (Stage 4 Time-Series Signal Extraction)
  * `src/detect_trends.py` (Stage 5 Trend Trajectory Classifier)
  * `src/engineer_features.py` (Stage 6 ML Feature Matrix)
  * `src/train_forecaster.py` (Stage 7 Demand Forecasting Models)
  * `src/evaluate_models.py` (Stage 8 Evaluation & Figures)

### 1.3. Data Sources
The current dashboard loads real data directly from five processed CSV files and one trained ML model artifact:
1. `data/processed/monthly_consumer_signals.csv` (814 time-series monthly signal rows)
2. `data/processed/product_trend_classification.csv` (814 rows with trend scores)
3. `data/processed/dim_product.csv` (758 smartphone hardware models)
4. `data/processed/flipkart_mobiles_clean.csv` (3,006 e-commerce listings)
5. `data/processed/amazon_items_clean.csv` (720 e-commerce listings)
6. `outputs/demand_forecasts.csv` (154 test set actual vs. predicted values)
7. `models/demand_forecaster.joblib` (Trained Random Forest model artifact)

### 1.4. Calculation Verification

| Calculation Component | Implemented Status | Method / Data Provenance |
| :--- | :---: | :--- |
| **Sentiment Analysis** | **ACTUAL** | Calculated from 50,000 `review_text` strings using VADER `SentimentIntensityAnalyzer` (`vader_compound`, `vader_pos`, `vader_neu`, `vader_neg`). |
| **Trend Scores** | **ACTUAL** | Calculated from real data using rolling 3-month velocity growth ($\Delta V_{3M}$) and net sentiment momentum ($\text{SM}_t$) via Z-score composite formula: $S_{\text{trend}} = 0.4 \cdot Z_{\Delta V} + 0.4 \cdot Z_{\text{NSR}} + 0.2 \cdot Z_{\text{SM}}$. |
| **Demand Forecasting** | **ACTUAL** | Implemented using Random Forest Regressor trained on 80/20 chronological split predicting $V_{p,t+1}$ with test MAE = 8.00 reviews/month. |
| **Aspect Ratings** | **ACTUAL** | Aggregated from real reviewer aspect scores for Battery, Camera, Performance, Design, and Display across 50,000 reviews. |

### 1.5. Charts and Tables Currently Implemented
1. **Trend Status Donut Chart** (Plotly Pie chart showing `Peak Popular`, `Stable`, `Declining`, `Emerging`).
2. **Top Peak & Trending Models Table** (Interactive dataframe sorted by composite trend score).
3. **Time-Series Signal Trajectory Line Chart** (Dual-axis Plotly chart tracking Monthly Review Velocity $V_{p,t}$ vs. Net Sentiment Ratio $\text{NSR}_{p,t}$).
4. **Aspect Sentiment Radar Chart** (Multi-model polar polygon chart across 5 feature dimensions).
5. **Demand Forecast Scatter Plot** (Actual vs. Predicted velocity scatter with 1:1 diagonal ideal line).
6. **Product Master & E-Commerce Catalog Dataframes** (Interactive tables for `dim_product`, Flipkart, and Amazon).
7. **Price vs. Rating Scatter Matrix** (Plotly scatter comparing Price in INR, Rating Score, and Battery mAh).

### 1.6. Identified Hardcoded / Placeholder / Demo Values
* **Executive KPI Card 1**: Displayed `"50,000"` as a static string rather than dynamically computing `len(df_reviews)` or `df_signals['monthly_review_velocity'].sum()`.
* **Executive KPI Card 4**: Displayed `"8.00 Reviews"` as a static string rather than pulling `metrics['MAE']` directly from `outputs/stage7_model_summary.json`.
* **Demand Simulation Form (Tab 4)**: Un-slid model features in the interactive simulation form were filled with dummy zero values (`dummy_feat = {f: 0.0 for f in features_list}`) before passing to the Random Forest model.

### 1.7. Missing Project Components in Current Dashboard
1. **Dedicated Sentiment Analytics View**: Lacks brand-level and model-level sentiment breakdowns over time, positive/neutral/negative percentage stacked bars, and VADER distribution histograms.
2. **Dedicated Model Evaluation Page**: Lacks embedded evaluation metrics tables (MAE, RMSE, MAPE, $R^2$ across Ridge, Random Forest, and Gradient Boosting), SHAP / Feature Importance plots, and residual distribution charts.
3. **E-Commerce Price Elasticity Analytics**: Lacks discount depth analysis ($\text{Discount \%} = \frac{\text{MRP} - \text{Selling Price}}{\text{MRP}} \times 100$) vs. Review Velocity correlations.
4. **Multi-Product Head-to-Head Comparison**: Lacks side-by-side spec and sentiment comparison tables between two selected models.

---

## 2. Recommended Upgraded Dashboard Structure

To fully support the project objectives (**consumer signal extraction, sentiment analysis, trend detection, demand forecasting, e-commerce analysis, model evaluation**), the dashboard will be reorganized into 8 structured sections:

```
[TrendPulse Dashboard Architecture]
 ├── Section 1: Overview
 ├── Section 2: Trend Detection
 ├── Section 3: Sentiment Analysis
 ├── Section 4: Consumer/Review Signals
 ├── Section 5: E-Commerce Analysis
 ├── Section 6: Demand Forecast
 ├── Section 7: Product Comparison
 └── Section 8: Model Evaluation
```

### Section 1: Overview
* **Dynamic KPI Cards** (Calculated live from CSV datasets):
  * `Products Analyzed`: Total unique products in `dim_product` (758 models).
  * `Reviews Analyzed`: Total reviews in dataset (50,000 records).
  * `Average Rating`: Dataset mean star rating (e.g., 2.72 / 5.0).
  * `Average Sentiment`: Mean VADER compound score (+0.412).
  * `Trending Products Count`: Count of products classified as `Emerging Hot` or `Peak Popular`.
  * `Forecast MAE`: Live test set MAE (8.00 reviews/month).
* **System Summary**: Executive breakdown of total brands (35 brands across catalogs) and time horizon (2022–2025).

### Section 2: Trend Detection
* **Metrics**: Composite Trend Score ($S_{\text{trend}}$), Activity Level, Review Posting Frequency, Net Sentiment Ratio, 3M Velocity Growth Rate ($\Delta V_{3M}$).
* **Visualizations**:
  * Trend Status Distribution (Emerging, Peak, Stable, Declining).
  * Emerging Hot Trends Leaderboard.
  * Time-Series Trend Velocity Trajectories per Model.

### Section 3: Sentiment Analysis
* **Metrics**: Positive Count & %, Neutral Count & %, Negative Count & %, VADER Compound Score.
* **Visualizations**:
  * Overall Sentiment Distribution Breakdown.
  * Sentiment by Brand (Stacked Bar Chart across 35 brands).
  * Sentiment by Product Model.
  * Sentiment Over Time (Monthly Net Sentiment Ratio trajectories 2022–2025).

### Section 4: Consumer/Review Signals
> [!NOTE]
> Labelled strictly as **Consumer/Review Signals** to maintain academic honesty, acknowledging that retail reviews are post-purchase consumer feedback rather than live social-media streams.

* **Metrics**: Monthly Review Velocity ($V_{p,t}$), Review Frequency per Month, Helpful Votes Count, Verified Purchase Percentage.
* **Visualizations**:
  * Review Frequency Trajectory (Posting Volume over Time).
  * Aspect Rating Satisfaction Radar (Battery, Camera, Performance, Design, Display).
  * Helpfulness & Verification Weight Distribution.

### Section 5: E-Commerce Analysis
* **Metrics**: Selling Price, List/Original Price, Discount Amount, Discount Depth (%), Total Reviews.
* **Visualizations**:
  * Price vs. Rating Score Scatter Plot.
  * Flipkart Catalog Listings Table (3,006 listings with discount depth).
  * Amazon Item Catalog Table (720 items with ASINs and total review counts).
  * Price Elasticity vs. Demand Velocity Correlation.

### Section 6: Demand Forecast
* **Metrics**: Actual Demand Velocity ($V_{p,t}$), Predicted Demand Velocity ($\hat{V}_{p,t+1}$), Model MAE, RMSE, MAPE (%).
* **Visualizations & Interactive Components**:
  * Time-Series Actual vs. Predicted Demand Velocity Line Charts per Model.
  * Interactive Forecast Simulation Predictor (Input current velocity, sentiment, helpful votes $\rightarrow$ Output predicted next-month velocity).
  * Price-Segmented Forecast Performance.

### Section 7: Product Comparison
* **Side-by-Side Head-to-Head Comparison Engine**:
  * Select Product A vs. Product B.
  * Hardware Specifications Comparison Table (SoC, RAM, Storage, 5G, Battery, Refresh Rate).
  * Aspect Rating Comparison Radar Chart.
  * Review Velocity & Sentiment Trajectory Comparison.

### Section 8: Model Evaluation
* **Metrics**: MAE, RMSE, MAPE (%), $R^2$ Score across all benchmarked architectures.
* **Visualizations**:
  * Model Benchmark Comparison Table (Naive Lag-1 vs. Ridge Regression vs. Random Forest vs. Gradient Boosting).
  * Top 10 Feature Importance Bar Plot (`outputs/figures/feature_importances.png`).
  * Actual vs. Predicted Scatter Plot with 1:1 Reference Line (`outputs/figures/actual_vs_predicted.png`).
  * Residual Error Histogram & KDE Curve (`outputs/figures/residual_distribution.png`).
  * Brand-Level Error Breakdown Table.
