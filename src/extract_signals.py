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

reviews_file = os.path.join(processed_dir, "fact_review_sentiments.csv")
dim_product_file = os.path.join(processed_dir, "dim_product.csv")
output_file = os.path.join(processed_dir, "monthly_consumer_signals.csv")
summary_file = os.path.join(outputs_dir, "stage4_signals_summary.json")

print("Starting Stage 4: Consumer & Social Signal Extraction...")
print(f"Reading enriched review dataset from {reviews_file}...")

if not os.path.exists(reviews_file):
    raise FileNotFoundError(f"Review sentiments dataset not found at {reviews_file}. Please run Stage 3 first.")

df_reviews = pd.read_csv(reviews_file)
print(f"Loaded {len(df_reviews):,} review records.")

# Ensure review_date is datetime and extract YYYY-MM
df_reviews['review_date'] = pd.to_datetime(df_reviews['review_date'], errors='coerce')
df_reviews['year_month'] = df_reviews['review_date'].dt.to_period('M').astype(str)

# Standardize brand and model for group aggregation
df_reviews['brand_std'] = df_reviews['brand'].astype(str).str.strip().str.upper()
df_reviews['model_std'] = df_reviews['model'].astype(str).str.strip().str.upper()

# Map Verified Purchase to numeric weight (Verified = 1.2, Non-verified = 1.0)
df_reviews['confidence_weight'] = np.where(df_reviews['verified_purchase'] == True, 1.2, 1.0)

# Weighted sentiment calculation
df_reviews['weighted_sentiment'] = df_reviews['sentiment_score'] * df_reviews['confidence_weight']

# Group by brand, model, and year_month
print("Aggregating time-series consumer signals by model and year-month...")
grouped = df_reviews.groupby(['brand_std', 'model_std', 'year_month'])

signals_list = []

for (brand, model, ym), group in grouped:
    total_reviews = len(group)
    pos_reviews = (group['sentiment'] == 'Positive').sum()
    neg_reviews = (group['sentiment'] == 'Negative').sum()
    neu_reviews = (group['sentiment'] == 'Neutral').sum()
    
    net_sentiment_ratio = float((pos_reviews - neg_reviews) / total_reviews) if total_reviews > 0 else 0.0
    avg_vader_compound = float(group['vader_compound'].mean())
    avg_rating = float(group['rating'].mean())
    
    total_helpful_votes = int(group['helpful_votes'].sum())
    avg_helpful_votes = float(group['helpful_votes'].mean())
    verified_pct = float((group['verified_purchase'].sum() / total_reviews) * 100)
    
    avg_battery = float(group['battery_life_rating'].mean())
    avg_camera = float(group['camera_rating'].mean())
    avg_performance = float(group['performance_rating'].mean())
    avg_design = float(group['design_rating'].mean())
    avg_display = float(group['display_rating'].mean())
    avg_aspect_composite = float(group['overall_aspect_avg'].mean())
    
    signals_list.append({
        'brand': brand,
        'model': model,
        'year_month': ym,
        'monthly_review_velocity': total_reviews,
        'positive_reviews': int(pos_reviews),
        'negative_reviews': int(neg_reviews),
        'neutral_reviews': int(neu_reviews),
        'net_sentiment_ratio': round(net_sentiment_ratio, 4),
        'avg_vader_compound': round(avg_vader_compound, 4),
        'avg_star_rating': round(avg_rating, 2),
        'total_helpful_votes': total_helpful_votes,
        'avg_helpful_votes': round(avg_helpful_votes, 2),
        'verified_purchase_pct': round(verified_pct, 2),
        'avg_battery_rating': round(avg_battery, 2),
        'avg_camera_rating': round(avg_camera, 2),
        'avg_performance_rating': round(avg_performance, 2),
        'avg_design_rating': round(avg_design, 2),
        'avg_display_rating': round(avg_display, 2),
        'avg_aspect_composite': round(avg_aspect_composite, 2)
    })

df_signals = pd.DataFrame(signals_list)
df_signals = df_signals.sort_values(by=['brand', 'model', 'year_month']).reset_index(drop=True)

# Save Signals Output
df_signals.to_csv(output_file, index=False)
print(f"Saved monthly consumer signals dataset to {output_file} (Shape: {df_signals.shape})")

# Stage 4 Summary JSON
unique_models = int(df_signals['model'].nunique())
time_periods = sorted(df_signals['year_month'].unique().tolist())
total_signal_buckets = len(df_signals)

stage4_summary = {
    "stage": "Stage 4 - Consumer & Social Signal Extraction",
    "total_signal_buckets_created": total_signal_buckets,
    "unique_models_tracked": unique_models,
    "time_period_range": {
        "start_period": time_periods[0] if time_periods else None,
        "end_period": time_periods[-1] if time_periods else None,
        "total_months_spanned": len(time_periods)
    },
    "monthly_review_velocity_stats": {
        "min": int(df_signals['monthly_review_velocity'].min()),
        "max": int(df_signals['monthly_review_velocity'].max()),
        "mean": float(df_signals['monthly_review_velocity'].mean())
    },
    "overall_net_sentiment_ratio_mean": float(df_signals['net_sentiment_ratio'].mean()),
    "overall_avg_vader_compound_mean": float(df_signals['avg_vader_compound'].mean())
}

with open(summary_file, 'w', encoding='utf-8') as f:
    json.dump(stage4_summary, f, indent=2)

print(f"Saved Stage 4 summary to {summary_file}")
print("Stage 4 Consumer & Social Signal Extraction completed successfully!")
