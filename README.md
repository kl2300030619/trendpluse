# ⚡ TrendPulse

**Real-Time Social Signals for E-Commerce Trend Detection and Demand Forecasting**

TrendPulse is a final-year B.Tech project system designed to analyze e-commerce product information, specifications, pricing, and consumer/review sentiment signals to detect emerging product trends and forecast product demand velocity.

---

## 🚀 Key Features

* **Dataset Audit & Pipeline Integrity**: Empirical audit of 4 raw CSV datasets preserving raw source files without synthetic data or unvalidated product matches.
* **Aspect-Based NLP Sentiment Engine**: VADER sentiment intensity scoring and aspect-based rating analysis (Battery, Camera, Performance, Design, Display).
* **Consumer & Social Signal Extraction**: Time-series extraction of monthly review velocity ($V_{p,t}$), Net Sentiment Ratios ($\text{NSR}_{p,t}$), and community helpfulness engagement.
* **Composite Trend Detection**: Dynamic classification of product trajectories into `Emerging Hot Trend`, `Peak Popular`, `Stable`, and `Declining` segments based on rolling velocity growth rates and sentiment momentum.
* **Supervised Demand Forecasting**: Machine Learning models (Random Forest, Gradient Boosting, Ridge Regression) predicting next-month review velocity ($V_{p,t+1}$) with a **21.8% error reduction (MAE: 8.00 reviews/month)** over naive baselines.
* **Interactive Web Dashboard**: Streamlit-powered dark mode dashboard (`app.py`) featuring interactive trend filtering, aspect radar charts, demand simulation, and hardware specification scatter plots.

---

## 📂 Project Architecture & File Structure

```text
TrendPulse/
├── data/
│   ├── raw/                           # Original raw dataset files (Preserved)
│   │   ├── 20191226-items.csv
│   │   ├── Flipkart_Mobiles.csv
│   │   ├── Mobile Reviews Sentiment.csv
│   │   └── smartphones.csv
│   └── processed/                     # Cleaned & enriched datasets
│       ├── amazon_items_clean.csv
│       ├── dim_product.csv            # Product Master Catalog (758 models)
│       ├── fact_review_sentiments.csv # 50,000 VADER sentiment records
│       ├── flipkart_mobiles_clean.csv
│       ├── feature_matrix.csv         # Supervised ML feature matrix (770 x 51)
│       ├── monthly_consumer_signals.csv # 814 time-series signal buckets
│       ├── product_trend_classification.csv
│       └── smartphones_clean.csv
├── models/
│   └── demand_forecaster.joblib       # Trained Random Forest model artifact
├── outputs/
│   ├── figures/                       # High-resolution evaluation charts
│   │   ├── actual_vs_predicted.png
│   │   ├── feature_importances.png
│   │   └── residual_distribution.png
│   ├── dataset_audit.md               # Empirical dataset audit document
│   ├── demand_forecasts.csv           # Model test set predictions
│   ├── model_evaluation_report.md     # Detailed Stage 8 evaluation report
│   ├── project_plan.md                # 10-Stage high-level project plan
│   ├── stage3_nlp_summary.json
│   ├── stage4_signals_summary.json
│   ├── stage5_trend_summary.json
│   ├── stage6_feature_summary.json
│   ├── stage7_model_summary.json
│   └── stage8_evaluation_summary.json
├── src/
│   ├── clean_data.py                  # Stage 2: Data cleaning pipeline
│   ├── nlp_sentiment.py               # Stage 3: VADER NLP sentiment engine
│   ├── extract_signals.py             # Stage 4: Time-series signal extraction
│   ├── detect_trends.py               # Stage 5: Trend trajectory classifier
│   ├── engineer_features.py           # Stage 6: ML feature engineering
│   ├── train_forecaster.py            # Stage 7: Demand forecasting models
│   └── evaluate_models.py             # Stage 8: Model evaluation & figures
├── tests/
│   └── test_pipeline.py               # Integration & unit test suite
├── app.py                             # Stage 9: Interactive Streamlit Dashboard
└── README.md                          # Project documentation
```

---

## 💻 Installation & Quickstart Guide

### 1. Prerequisites
Ensure Python 3.9+ is installed.

### 2. Install Required Packages
```bash
pip install pandas numpy scikit-learn vaderSentiment textblob xgboost lightgbm joblib matplotlib seaborn streamlit plotly altair pytest
```

### 3. Run Pipeline End-to-End
Execute the sequential pipeline modules from terminal:

```bash
# Stage 2: Data Cleaning
python src/clean_data.py

# Stage 3: NLP & Sentiment Analysis
python src/nlp_sentiment.py

# Stage 4: Consumer & Social Signal Extraction
python src/extract_signals.py

# Stage 5: Product Trend Detection
python src/detect_trends.py

# Stage 6: Feature Engineering
python src/engineer_features.py

# Stage 7: Train Demand Forecasting Models
python src/train_forecaster.py

# Stage 8: Model Evaluation & Figures
python src/evaluate_models.py
```

### 4. Run Automated Unit Tests
```bash
pytest tests/test_pipeline.py
```

### 5. Launch Interactive Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 📊 Summary of Model Performance

* **Best Model**: **Random Forest Regressor**
* **MAE**: **8.00 reviews/month**
* **RMSE**: **10.76 reviews/month**
* **MAPE**: **16.14%**
* **$R^2$ Variance Explained**: **0.5714**

Top Predictive Drivers:
1. `velocity_roll_mean_3m` (46.92%)
2. `monthly_review_velocity` (23.09%)
3. `nsr_roll_mean_3m` (2.50%)

---

## 📜 Academic Disclaimer
TrendPulse uses review velocity and aspect sentiment as demand proxies. Live real-time social media streaming (e.g. X/Twitter API, Reddit API) requires external API credentials not present in static CSV datasets.
