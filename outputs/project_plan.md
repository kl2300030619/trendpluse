# TrendPulse: High-Level Project Plan

## Project Title
**Real-Time Social Signals for E-Commerce Trend Detection and Demand Forecasting**

## Overview
TrendPulse is designed to analyze e-commerce product information, specifications, pricing, and consumer/review signals to detect emerging product trends and forecast product demand dynamics.

---

## Stage 1 - Dataset Audit

* **Objective**: Perform an empirical inspection of all raw datasets to document dimensions, schema, missing values, duplicates, identifiers, demand proxies, and data limitations without mutating raw files.
* **Input**: Raw CSV datasets (`20191226-items.csv`, `Flipkart_Mobiles.csv`, `Mobile Reviews Sentiment.csv`, `smartphones.csv`).
* **Processing**:
  * Execute standard inspection scripts to calculate row/column counts, data types, missing value percentages, and duplicate counts.
  * Evaluate brand and model overlap across datasets.
  * Analyze demand proxy availability and social signal limitations.
  * Document findings in structured audit reports.
* **Output**: `outputs/dataset_audit.md` and `outputs/project_plan.md`.
* **Suggested Python Libraries**: `pandas`, `numpy`, `os`, `json`, `glob`.
* **Testing Approach**: Validate row counts and checksums against disk size; verify zero file mutations occurred inside `data/raw/`.

---

## Stage 2 - Data Cleaning

* **Objective**: Clean raw datasets, handle missing values, eliminate duplicates, standardize text fields, and construct a normalized Product Master table.
* **Input**: Raw CSV datasets from Stage 1.
* **Processing**:
  * Remove 108 exact duplicate rows from `Flipkart_Mobiles.csv`.
  * Replace implicit missing price values (`0.0`) in `20191226-items.csv` with standard null indicators (`NaN`).
  * Normalize brand names to uppercase standardized tokens (`APPLE`, `SAMSUNG`, `ONEPLUS`, `XIAOMI`, etc.).
  * Standardize model names by removing extraneous memory strings from `smartphones.csv` models.
  * Construct a unified `dim_product` table with a generated unique surrogate key `product_id`.
  * Save cleaned tables to `data/processed/`.
* **Output**: `data/processed/dim_product.csv`, `data/processed/fact_ecommerce_catalog.csv`, `data/processed/fact_reviews_clean.csv`.
* **Suggested Python Libraries**: `pandas`, `numpy`, `re`.
* **Testing Approach**: Verify zero duplicates remain; confirm missing value count reductions; test primary key uniqueness on `product_id`.

---

## Stage 3 - NLP/Sentiment Analysis

* **Objective**: Process review text and validate sentiment labels and aspect-specific ratings for product trend modeling.
* **Input**: Cleaned review dataset (`data/processed/fact_reviews_clean.csv`).
* **Processing**:
  * Clean review text (lowercasing, punctuation removal, stop-word filtering).
  * Validate pre-assigned sentiment labels against VADER / TextBlob sentiment polarity scores.
  * Compute aggregate sentiment index (Positive = +1, Neutral = 0, Negative = -1) per review.
  * Extract aspect satisfaction scores for Battery, Camera, Performance, Design, and Display features.
* **Output**: `data/processed/fact_review_sentiments.csv` with sentiment scores and aspect indexes.
* **Suggested Python Libraries**: `nltk`, `vaderSentiment`, `textblob`, `transformers`, `scikit-learn`.
* **Testing Approach**: Compare model-predicted sentiment with dataset sentiment labels using Confusion Matrix and Accuracy/F1-score.

---

## Stage 4 - Consumer/Social Signal Extraction

* **Objective**: Extract consumer engagement and feedback velocity signals to create time-series signal metrics.
* **Input**: `fact_review_sentiments.csv`, `dim_product.csv`.
* **Processing**:
  * Parse review timestamp strings (`review_date`) into Year-Month time periods (`YYYY-MM`).
  * Calculate monthly review posting velocity ($V_{p,t} = \text{count of reviews for product } p \text{ in month } t$).
  * Aggregate monthly net sentiment ratio ($\text{NSR}_{p,t} = \frac{\text{Positive} - \text{Negative}}{\text{Total Reviews}}$).
  * Compute helpful vote engagement weights and verified purchase confidence weights.
* **Output**: `data/processed/monthly_consumer_signals.csv`.
* **Suggested Python Libraries**: `pandas`, `numpy`, `datetime`.
* **Testing Approach**: Assert monotonic date order per product group; check for missing time periods and perform zero-filling where appropriate.

---

## Stage 5 - Trend Detection

* **Objective**: Identify emerging, booming, declining, or stable product trends based on consumer signal trajectories over time.
* **Input**: `monthly_consumer_signals.csv`, `dim_product.csv`.
* **Processing**:
  * Calculate rolling 3-month review velocity growth rates ($\Delta V_{p,t}$).
  * Compute Sentiment Momentum ($\text{SM}_{p,t} = \text{NSR}_{p,t} - \text{NSR}_{p,t-1}$).
  * Classify products into trend categories (`Emerging Trend`, `Peak Hot`, `Declining`, `Stable`) using rule-based thresholding and clustering algorithms.
  * Identify key trending product features (e.g., 5G, 120Hz display, 108MP camera).
* **Output**: `data/processed/product_trend_classification.csv`.
* **Suggested Python Libraries**: `pandas`, `scipy`, `scikit-learn` (K-Means, DBSCAN).
* **Testing Approach**: Validate trend classification distribution; verify top-ranked trending products against manual trajectory plots.

---

## Stage 6 - Feature Engineering

* **Objective**: Build a unified time-series feature matrix combining hardware specifications, price elasticity, sentiment momentum, and lagged velocity features for predictive modeling.
* **Input**: `dim_product.csv`, `fact_ecommerce_catalog.csv`, `monthly_consumer_signals.csv`, `product_trend_classification.csv`.
* **Processing**:
  * Encode hardware specifications (RAM, Storage, 5G boolean, Refresh Rate, Battery mAh).
  * Compute price discount percentages ($\text{Discount \%} = \frac{\text{Original Price} - \text{Selling Price}}{\text{Original Price}} \times 100$).
  * Create time-series lag features (review velocity at $t-1, t-2, t-3$, sentiment score at $t-1, t-2$).
  * Compute rolling mean and rolling standard deviation features.
  * Normalize continuous numerical features using StandardScaler / MinMaxScaler.
* **Output**: `data/processed/feature_matrix.csv`.
* **Suggested Python Libraries**: `pandas`, `numpy`, `scikit-learn`.
* **Testing Approach**: Verify absence of target leakage; check correlation matrix for extreme multicollinearity; validate train-test split temporal boundaries.

---

## Stage 7 - Demand Forecasting

* **Objective**: Build and train machine learning and time-series models to forecast future review velocity (demand proxy) for smartphone models.
* **Input**: `data/processed/feature_matrix.csv`.
* **Processing**:
  * Split time-series feature matrix chronologically into training, validation, and testing sets.
  * Train baseline statistical models (ARIMA / Exponential Smoothing).
  * Train Machine Learning regression models (Random Forest Regressor, XGBoost, LightGBM).
  * Train temporal deep learning or sequence models if appropriate.
  * Hyperparameter tuning using TimeSeriesSplit cross-validation.
* **Output**: Trained model artifacts (`models/demand_forecaster.pkl`), predictions dataset (`outputs/demand_forecasts.csv`).
* **Suggested Python Libraries**: `statsmodels`, `scikit-learn`, `xgboost`, `lightgbm`, `joblib`.
* **Testing Approach**: Evaluate forecasts using TimeSeriesSplit cross-validation; compare ML models against baseline naive lag forecast.

---

## Stage 8 - Model Evaluation

* **Objective**: Rigorously evaluate demand forecasting performance and trend classification accuracy across product segments.
* **Input**: `outputs/demand_forecasts.csv`, actual target values from test set.
* **Processing**:
  * Calculate quantitative regression metrics: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), Mean Absolute Percentage Error (MAPE), and $R^2$ Score.
  * Calculate classification metrics for trend detection: Precision, Recall, F1-Score, ROC-AUC.
  * Analyze residual distribution errors across price segments (Budget vs Flagship).
  * Compute feature importance values (SHAP / Feature Importance plots).
* **Output**: `outputs/model_evaluation_report.md`, SHAP plot figures in `outputs/figures/`.
* **Suggested Python Libraries**: `scikit-learn`, `matplotlib`, `seaborn`, `shap`.
* **Testing Approach**: Verify residual normality and zero bias; audit prediction error across extreme outliers.

---

## Stage 9 - TrendPulse Dashboard

* **Objective**: Build an interactive web application to visualize product trends, sentiment analytics, specification comparisons, and demand forecasts for business stakeholders.
* **Input**: Processed datasets, model prediction files, and feature matrices.
* **Processing**:
  * Design multi-page user interface layout (Overview KPI Cards, Emerging Trends Leaderboard, Product Deep-Dive, Demand Forecast Explorer).
  * Implement interactive filtering by Brand, Price Range, 5G Support, and Date Range.
  * Render dynamic charts (Time-series trend lines, aspect sentiment radar charts, spec distribution scatter plots).
  * Integrate trained forecasting models for interactive parameter simulation.
* **Output**: Streamlit application (`app.py`, `components/`, `pages/`).
* **Suggested Python Libraries**: `streamlit`, `plotly`, `pandas`, `altair`.
* **Testing Approach**: Test UI responsiveness across viewports; verify interactive filter state persistence; test real-time page rendering speed under 2 seconds.

---

## Stage 10 - Testing and Documentation

* **Objective**: Conduct end-to-end integration testing, code quality verification, and prepare final academic/project documentation.
* **Input**: Entire TrendPulse codebase, processed datasets, dashboard application, and evaluation reports.
* **Processing**:
  * Implement automated unit tests for data cleaning pipelines and feature transformations (`pytest`).
  * Run static code analysis and linting (`flake8` / `black`).
  * Document installation guidelines, project structure, usage instructions, and reproducible execution scripts in `README.md`.
  * Compile comprehensive Final Project Report and Presentation Deck outlining methodology, results, limitations, and future work.
* **Output**: `tests/`, `README.md`, `docs/final_report.pdf`, `docs/presentation.pptx`.
* **Suggested Python Libraries**: `pytest`, `unittest`, `sphinx`.
* **Testing Approach**: Run complete automated test suite ensuring 100% test pass rate; perform end-to-end pipeline execution test from raw inputs to dashboard output.
