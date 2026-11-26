import os
import sys
import json
import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.metrics import classification_report, accuracy_score, f1_score

# type: ignore # pyrefly: ignore [missing-import]

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
processed_dir = os.path.join(project_root, "data", "processed")
outputs_dir = os.path.join(project_root, "outputs")

input_file = os.path.join(processed_dir, "mobile_reviews_clean.csv")
output_file = os.path.join(processed_dir, "fact_review_sentiments.csv")
summary_file = os.path.join(outputs_dir, "stage3_nlp_summary.json")

print("Starting Stage 3: NLP & Sentiment Analysis...")
print(f"Reading input reviews from {input_file}...")

if not os.path.exists(input_file):
    raise FileNotFoundError(f"Cleaned reviews dataset not found at {input_file}. Please run Stage 2 first.")

df = pd.read_csv(input_file)
print(f"Loaded {len(df):,} reviews with {len(df.columns)} columns.")

# 1. Text Normalization
df['clean_review_text'] = df['review_text'].astype(str).str.lower().str.strip()

# 2. VADER Sentiment Scoring
analyzer = SentimentIntensityAnalyzer()
print("Computing VADER sentiment scores for 50,000 reviews...")

vader_scores = df['clean_review_text'].apply(lambda x: analyzer.polarity_scores(x))
vader_df = pd.DataFrame(list(vader_scores))

df['vader_compound'] = vader_df['compound']
df['vader_pos'] = vader_df['pos']
df['vader_neu'] = vader_df['neu']
df['vader_neg'] = vader_df['neg']

# Classify VADER sentiment
def classify_vader(compound):
    if compound >= 0.05:
        return 'Positive'
    elif compound <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

df['vader_sentiment'] = df['vader_compound'].apply(classify_vader)

# 3. Model Sentiment Validation
accuracy = float(accuracy_score(df['sentiment'], df['vader_sentiment']))
f1_macro = float(f1_score(df['sentiment'], df['vader_sentiment'], average='macro'))

print(f"\n--- Sentiment Model Validation ---")
print(f"VADER vs. Pre-labeled Sentiment Accuracy: {accuracy*100:.2f}%")
print(f"VADER vs. Pre-labeled Sentiment Macro F1-Score: {f1_macro:.4f}")

# 4. Aspect-Based Rating Analytics
aspect_cols = ['battery_life_rating', 'camera_rating', 'performance_rating', 'design_rating', 'display_rating']
df['aspect_mean_rating'] = df[aspect_cols].mean(axis=1).round(2)
df['aspect_min_rating'] = df[aspect_cols].min(axis=1)
df['aspect_max_rating'] = df[aspect_cols].max(axis=1)

# Aspect Sentiment Correlation
df['net_sentiment_numeric'] = df['sentiment'].map({'Positive': 1, 'Neutral': 0, 'Negative': -1})

# 5. Save Output
df.to_csv(output_file, index=False)
print(f"\nSaved enriched sentiment dataset to {output_file} (Shape: {df.shape})")

# 6. Save Stage 3 Summary Metrics
sentiment_counts = df['sentiment'].value_counts().to_dict()
vader_counts = df['vader_sentiment'].value_counts().to_dict()
aspect_averages = {col: float(df[col].mean()) for col in aspect_cols}

stage3_summary = {
    "stage": "Stage 3 - NLP / Sentiment Analysis",
    "total_reviews_analyzed": len(df),
    "unique_review_texts": int(df['clean_review_text'].nunique()),
    "pre_labeled_sentiment_distribution": sentiment_counts,
    "vader_predicted_sentiment_distribution": vader_counts,
    "model_validation": {
        "accuracy_pct": round(accuracy * 100, 2),
        "f1_score_macro": round(f1_macro, 4)
    },
    "average_aspect_ratings": aspect_averages,
    "vader_compound_mean": float(df['vader_compound'].mean()),
    "vader_compound_min": float(df['vader_compound'].min()),
    "vader_compound_max": float(df['vader_compound'].max())
}

with open(summary_file, 'w', encoding='utf-8') as f:
    json.dump(stage3_summary, f, indent=2)

print(f"Saved Stage 3 summary to {summary_file}")
print("Stage 3 NLP & Sentiment Analysis completed successfully!")
