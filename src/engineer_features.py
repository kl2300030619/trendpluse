import os
import sys
import json
import pandas as pd
import numpy as np

# type: ignore # pyrefly: ignore [missing-import]

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
processed_dir = os.path.join(project_root, "data", "processed")
outputs_dir = os.path.join(project_root, "outputs")

trends_file = os.path.join(processed_dir, "product_trend_classification.csv")
dim_product_file = os.path.join(processed_dir, "dim_product.csv")
flipkart_file = os.path.join(processed_dir, "flipkart_mobiles_clean.csv")

output_file = os.path.join(processed_dir, "feature_matrix.csv")
summary_file = os.path.join(outputs_dir, "stage6_feature_summary.json")

print("Starting Stage 6: Feature Engineering...")
print(f"Reading trend dataset from {trends_file}...")

if not os.path.exists(trends_file):
    raise FileNotFoundError(f"Trends dataset not found at {trends_file}. Please run Stage 5 first.")

df_trends = pd.read_csv(trends_file)
print(f"Loaded {len(df_trends):,} trend signal records.")

# Sort chronologically by brand, model, year_month
df_trends = df_trends.sort_values(by=['brand', 'model', 'year_month']).reset_index(drop=True)

# 1. Create Time-Series Lag Features per Model
print("Generating time-series lag and rolling statistics features...")

grouped = df_trends.groupby(['brand', 'model'])

# Lags for velocity
df_trends['velocity_lag1'] = grouped['monthly_review_velocity'].shift(1)
df_trends['velocity_lag2'] = grouped['monthly_review_velocity'].shift(2)
df_trends['velocity_lag3'] = grouped['monthly_review_velocity'].shift(3)

# Lags for Net Sentiment Ratio
df_trends['nsr_lag1'] = grouped['net_sentiment_ratio'].shift(1)
df_trends['nsr_lag2'] = grouped['net_sentiment_ratio'].shift(2)

# Lags for VADER compound
df_trends['vader_lag1'] = grouped['avg_vader_compound'].shift(1)

# Rolling window statistics (3-month window)
df_trends['velocity_roll_mean_3m'] = grouped['monthly_review_velocity'].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
df_trends['velocity_roll_std_3m'] = grouped['monthly_review_velocity'].transform(lambda x: x.shift(1).rolling(3, min_periods=1).std()).fillna(0)

df_trends['nsr_roll_mean_3m'] = grouped['net_sentiment_ratio'].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())

# 2. Define Target Variable: Next Month's Review Velocity (t+1)
df_trends['target_next_month_velocity'] = grouped['monthly_review_velocity'].shift(-1)

# 3. Merge Hardware Specifications from dim_product / smartphones
if os.path.exists(dim_product_file):
    df_prod = pd.read_csv(dim_product_file)
    df_prod['model_std'] = df_prod['model'].astype(str).str.strip().str.upper()
    df_prod['brand_std'] = df_prod['smartphone_brand'].astype(str).str.strip().str.upper()
    
    # Selected specs columns
    spec_cols = ['model_std', 'price_inr', 'rating_score', 'ram_gb', 'storage_gb', 'has_5g', 'has_nfc', 'display_inches', 'refresh_rate_hz', 'battery_mah', 'charging_watt', 'rear_camera_main_mp']
    df_specs_sub = df_prod[[c for c in spec_cols if c in df_prod.columns]].drop_duplicates(subset=['model_std'])
    
    df_features = pd.merge(df_trends, df_specs_sub, left_on='model', right_on='model_std', how='left')
    df_features = df_features.drop(columns=['model_std'], errors='ignore')
else:
    df_features = df_trends.copy()

# Fill missing target rows (last month of dataset has no t+1 target)
df_model_matrix = df_features.dropna(subset=['velocity_lag1', 'target_next_month_velocity']).copy()

# Save complete feature matrix
df_model_matrix.to_csv(output_file, index=False)
print(f"Saved complete feature matrix to {output_file} (Shape: {df_model_matrix.shape})")

# Stage 6 Summary JSON
feature_columns = df_model_matrix.columns.tolist()
num_features = len(feature_columns)
lag_features = [c for c in feature_columns if 'lag' in c or 'roll' in c]
spec_features = [c for c in ['price_inr', 'rating_score', 'ram_gb', 'storage_gb', 'has_5g', 'display_inches', 'refresh_rate_hz', 'battery_mah'] if c in feature_columns]

stage6_summary = {
    "stage": "Stage 6 - Feature Engineering",
    "total_feature_rows": len(df_model_matrix),
    "total_columns": num_features,
    "target_variable": "target_next_month_velocity",
    "lag_and_rolling_features": lag_features,
    "hardware_spec_features": spec_features,
    "missing_values_in_matrix": int(df_model_matrix.isnull().sum().sum()),
    "unique_models_in_matrix": int(df_model_matrix['model'].nunique())
}

with open(summary_file, 'w', encoding='utf-8') as f:
    json.dump(stage6_summary, f, indent=2)

print(f"Saved Stage 6 summary to {summary_file}")
print("Stage 6 Feature Engineering completed successfully!")
