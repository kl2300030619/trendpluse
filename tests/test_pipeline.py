import os
import pytest
import pandas as pd

# type: ignore # pyrefly: ignore [missing-import]

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
processed_dir = os.path.join(project_root, "data", "processed")
outputs_dir = os.path.join(project_root, "outputs")
models_dir = os.path.join(project_root, "models")

def test_processed_files_exist():
    """Verify all processed data files exist and are non-empty."""
    expected_files = [
        "flipkart_mobiles_clean.csv",
        "amazon_items_clean.csv",
        "mobile_reviews_clean.csv",
        "smartphones_clean.csv",
        "dim_product.csv",
        "fact_review_sentiments.csv",
        "monthly_consumer_signals.csv",
        "product_trend_classification.csv",
        "feature_matrix.csv"
    ]
    for fname in expected_files:
        fp = os.path.join(processed_dir, fname)
        assert os.path.exists(fp), f"Missing processed file: {fname}"
        assert os.path.getsize(fp) > 0, f"File is empty: {fname}"

def test_model_artifact_exists():
    """Verify trained model artifact exists."""
    model_fp = os.path.join(models_dir, "demand_forecaster.joblib")
    assert os.path.exists(model_fp), "Model artifact demand_forecaster.joblib missing!"

def test_dim_product_uniqueness():
    """Verify product_id primary key uniqueness in Product Master Table."""
    df_prod = pd.read_csv(os.path.join(processed_dir, "dim_product.csv"))
    assert 'product_id' in df_prod.columns, "product_id column missing in dim_product"
    assert df_prod['product_id'].nunique() == len(df_prod), "Duplicate product_id found in dim_product"

def test_evaluation_outputs():
    """Verify Stage 8 evaluation report and figures exist."""
    report_fp = os.path.join(outputs_dir, "model_evaluation_report.md")
    assert os.path.exists(report_fp), "model_evaluation_report.md missing!"
    
    fig_dir = os.path.join(outputs_dir, "figures")
    for fig_name in ["feature_importances.png", "actual_vs_predicted.png", "residual_distribution.png"]:
        assert os.path.exists(os.path.join(fig_dir, fig_name)), f"Missing figure: {fig_name}"

if __name__ == "__main__":
    pytest.main([__file__])
