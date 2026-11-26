import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

# type: ignore # pyrefly: ignore [missing-import]

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
processed_dir = os.path.join(project_root, "data", "processed")
outputs_dir = os.path.join(project_root, "outputs")
models_dir = os.path.join(project_root, "models")

os.makedirs(models_dir, exist_ok=True)

feature_file = os.path.join(processed_dir, "feature_matrix.csv")
predictions_file = os.path.join(outputs_dir, "demand_forecasts.csv")
summary_file = os.path.join(outputs_dir, "stage7_model_summary.json")

print("Starting Stage 7: Demand Forecasting Models & Evaluation...")
print(f"Reading feature matrix from {feature_file}...")

if not os.path.exists(feature_file):
    raise FileNotFoundError(f"Feature matrix dataset not found at {feature_file}. Please run Stage 6 first.")

df = pd.read_csv(feature_file)
print(f"Loaded {len(df):,} sample records.")

# Sort chronologically
df = df.sort_values(by=['year_month', 'brand', 'model']).reset_index(drop=True)

# Select candidate feature columns
feature_cols = [
    'monthly_review_velocity', 'net_sentiment_ratio', 'avg_vader_compound',
    'avg_star_rating', 'total_helpful_votes', 'verified_purchase_pct',
    'velocity_growth_1m_pct', 'velocity_growth_3m_pct', 'sentiment_momentum',
    'composite_trend_score', 'velocity_lag1', 'velocity_lag2', 'velocity_lag3',
    'nsr_lag1', 'nsr_lag2', 'vader_lag1', 'velocity_roll_mean_3m', 'velocity_roll_std_3m',
    'nsr_roll_mean_3m'
]

# Add hardware specs if available
for spec in ['price_inr', 'rating_score', 'ram_gb', 'storage_gb', 'has_5g', 'display_inches', 'refresh_rate_hz', 'battery_mah']:
    if spec in df.columns:
        feature_cols.append(spec)

target_col = 'target_next_month_velocity'

# Filter available features
available_features = [c for c in feature_cols if c in df.columns]

X = df[available_features].copy()
y = df[target_col].copy()

# Drop columns that are entirely NaN
X = X.dropna(axis=1, how='all')
valid_features = X.columns.tolist()

print(f"Using {len(valid_features)} numerical features for model training.")

# Impute missing values in feature set
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=valid_features)

# Chronological Train-Test Split (80% Train, 20% Test)
split_idx = int(len(df) * 0.8)

X_train, X_test = X_imputed.iloc[:split_idx], X_imputed.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
meta_test = df.iloc[split_idx:][['brand', 'model', 'year_month', target_col, 'velocity_lag1']].copy()

print(f"Train samples: {len(X_train):,}, Test samples: {len(X_test):,}")

# Evaluation Function
def eval_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1))) * 100)
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE_pct": round(mape, 2), "R2_Score": round(r2, 4)}

model_results = {}
trained_models = {}

# 1. Baseline Model: Naive Lag-1 Predictor
baseline_preds = meta_test['velocity_lag1']
model_results['Baseline_Naive_Lag1'] = eval_metrics(y_test, baseline_preds)

# 2. Ridge Regression
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
ridge_preds = ridge.predict(X_test)
model_results['Ridge_Regression'] = eval_metrics(y_test, ridge_preds)
trained_models['Ridge_Regression'] = ridge

# 3. Random Forest Regressor
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
model_results['Random_Forest'] = eval_metrics(y_test, rf_preds)
trained_models['Random_Forest'] = rf

# 4. Gradient Boosting Regressor
gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, random_state=42)
gb.fit(X_train, y_train)
gb_preds = gb.predict(X_test)
model_results['Gradient_Boosting'] = eval_metrics(y_test, gb_preds)
trained_models['Gradient_Boosting'] = gb

# Identify Best Model by lowest MAE
best_model_name = min(model_results.keys(), key=lambda k: model_results[k]['MAE'])
best_metrics = model_results[best_model_name]
print(f"\n--- Model Evaluation Results ---")
for m_name, m_eval in model_results.items():
    print(f"{m_name:25s} | MAE: {m_eval['MAE']:6.2f} | RMSE: {m_eval['RMSE']:6.2f} | MAPE: {m_eval['MAPE_pct']:6.2f}% | R2: {m_eval['R2_Score']:6.4f}")

print(f"\nBest Model Selected: {best_model_name} (MAE: {best_metrics['MAE']})")

# Save Best Model Artifact
best_model_obj = trained_models.get(best_model_name, rf)
model_save_path = os.path.join(models_dir, "demand_forecaster.joblib")
joblib.dump({
    'model': best_model_obj,
    'imputer': imputer,
    'features': valid_features,
    'model_name': best_model_name,
    'metrics': best_metrics
}, model_save_path)
print(f"Saved trained model artifact to {model_save_path}")

# Attach predictions to test metadata
meta_test['predicted_next_month_velocity'] = best_model_obj.predict(X_test) if best_model_name != 'Baseline_Naive_Lag1' else baseline_preds
meta_test['absolute_error'] = np.abs(meta_test[target_col] - meta_test['predicted_next_month_velocity']).round(2)

meta_test.to_csv(predictions_file, index=False)
print(f"Saved demand predictions to {predictions_file}")

# Save Stage 7 Summary JSON
stage7_summary = {
    "stage": "Stage 7 - Demand Forecasting Models",
    "total_samples": len(df),
    "train_samples": len(X_train),
    "test_samples": len(X_test),
    "target_variable": target_col,
    "features_count": len(valid_features),
    "model_performance_comparison": model_results,
    "best_model_selected": best_model_name,
    "best_model_metrics": best_metrics
}

with open(summary_file, 'w', encoding='utf-8') as f:
    json.dump(stage7_summary, f, indent=2)

print(f"Saved Stage 7 summary to {summary_file}")
print("Stage 7 Demand Forecasting completed successfully!")
