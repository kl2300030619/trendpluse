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

signals_file = os.path.join(processed_dir, "monthly_consumer_signals.csv")
dim_product_file = os.path.join(processed_dir, "dim_product.csv")
output_file = os.path.join(processed_dir, "product_trend_classification.csv")
summary_file = os.path.join(outputs_dir, "stage5_trend_summary.json")

print("Starting Stage 5: Product Trend Detection & Trajectory Classification...")
print(f"Reading consumer signals from {signals_file}...")

if not os.path.exists(signals_file):
    raise FileNotFoundError(f"Consumer signals dataset not found at {signals_file}. Please run Stage 4 first.")

df = pd.read_csv(signals_file)
print(f"Loaded {len(df):,} signal buckets.")

# Sort chronologically per brand & model
df = df.sort_values(by=['brand', 'model', 'year_month']).reset_index(drop=True)

# 1. Calculate Velocity Growth and Sentiment Momentum
print("Computing rolling velocity growth rates and sentiment momentum...")

# 1-month velocity growth percentage
df['velocity_1m_lag'] = df.groupby(['brand', 'model'])['monthly_review_velocity'].shift(1)
df['velocity_3m_lag'] = df.groupby(['brand', 'model'])['monthly_review_velocity'].shift(3)

df['velocity_growth_1m_pct'] = np.where(
    df['velocity_1m_lag'] > 0,
    ((df['monthly_review_velocity'] - df['velocity_1m_lag']) / df['velocity_1m_lag']) * 100,
    0.0
)

df['velocity_growth_3m_pct'] = np.where(
    df['velocity_3m_lag'] > 0,
    ((df['monthly_review_velocity'] - df['velocity_3m_lag']) / df['velocity_3m_lag']) * 100,
    0.0
)

# Sentiment Momentum
df['nsr_1m_lag'] = df.groupby(['brand', 'model'])['net_sentiment_ratio'].shift(1)
df['sentiment_momentum'] = (df['net_sentiment_ratio'] - df['nsr_1m_lag']).fillna(0.0)

# Composite Trend Momentum Index
# Weighted combination: 40% 3M Velocity Growth (scaled) + 40% Net Sentiment + 20% Sentiment Momentum
def z_score(series):
    std = series.std()
    return (series - series.mean()) / std if std > 0 else series * 0

df['z_velocity_growth'] = z_score(df['velocity_growth_3m_pct'].fillna(0))
df['z_net_sentiment'] = z_score(df['net_sentiment_ratio'])
df['z_sentiment_momentum'] = z_score(df['sentiment_momentum'])

df['composite_trend_score'] = (
    0.4 * df['z_velocity_growth'] +
    0.4 * df['z_net_sentiment'] +
    0.2 * df['z_sentiment_momentum']
).round(4)

# 2. Rule-Based Trend Trajectory Classification
def classify_trend(row):
    comp_score = row['composite_trend_score']
    vel_growth = row['velocity_growth_3m_pct']
    nsr = row['net_sentiment_ratio']
    
    if comp_score >= 0.75 and vel_growth >= 15.0 and nsr >= 0.30:
        return 'Emerging Hot Trend'
    elif comp_score >= 0.25 and nsr >= 0.20:
        return 'Peak Popular'
    elif comp_score <= -0.50 or vel_growth <= -20.0 or nsr < 0.0:
        return 'Declining'
    else:
        return 'Stable / Moderate'

df['trend_status'] = df.apply(classify_trend, axis=1)

# 3. Model-Level Aggregate Trend Classification (Latest Status per Model)
latest_df = df.sort_values(by='year_month').groupby(['brand', 'model']).last().reset_index()

# Save complete trend classification dataset
df.to_csv(output_file, index=False)
print(f"Saved trend classification dataset to {output_file} (Shape: {df.shape})")

# 4. Generate Stage 5 Summary
trend_status_counts = df['trend_status'].value_counts().to_dict()
latest_trend_counts = latest_df['trend_status'].value_counts().to_dict()

top_emerging_models = latest_df[latest_df['trend_status'] == 'Emerging Hot Trend'][['brand', 'model', 'composite_trend_score', 'velocity_growth_3m_pct', 'net_sentiment_ratio']].to_dict(orient='records')
top_peak_models = latest_df[latest_df['trend_status'] == 'Peak Popular'][['brand', 'model', 'composite_trend_score', 'velocity_growth_3m_pct', 'net_sentiment_ratio']].to_dict(orient='records')

stage5_summary = {
    "stage": "Stage 5 - Trend Detection & Classification",
    "total_monthly_records_analyzed": len(df),
    "all_time_trend_status_distribution": trend_status_counts,
    "latest_model_trend_status_distribution": latest_trend_counts,
    "top_emerging_hot_models": top_emerging_models,
    "top_peak_popular_models": top_peak_models,
    "metrics_computed": [
        "velocity_growth_1m_pct",
        "velocity_growth_3m_pct",
        "sentiment_momentum",
        "composite_trend_score",
        "trend_status"
    ]
}

with open(summary_file, 'w', encoding='utf-8') as f:
    json.dump(stage5_summary, f, indent=2)

print(f"Saved Stage 5 summary to {summary_file}")
print("Stage 5 Product Trend Detection completed successfully!")
