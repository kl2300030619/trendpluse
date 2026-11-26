import os
import sys
import pandas as pd  # type: ignore # pyrefly: ignore [missing-import]
import numpy as np  # type: ignore # pyrefly: ignore [missing-import]

# Determine project paths dynamically
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
raw_dir = os.path.join(project_root, "data", "raw")
processed_dir = os.path.join(project_root, "data", "processed")
user_downloads = os.path.join(os.path.expanduser("~"), "Downloads")

os.makedirs(processed_dir, exist_ok=True)

print(f"Project Root: {project_root}")
print("Starting Stage 2: Data Cleaning & Processing...")

def load_dataset(filename):
    p_raw = os.path.join(raw_dir, filename)
    p_dl = os.path.join(user_downloads, filename)
    
    # Check if data/raw file exists and is non-empty
    if os.path.exists(p_raw) and os.path.getsize(p_raw) > 0:
        target = p_raw
    elif os.path.exists(p_dl) and os.path.getsize(p_dl) > 0:
        target = p_dl
    else:
        raise FileNotFoundError(
            f"ERROR: Non-empty dataset '{filename}' not found.\n"
            f"  - Searched '{p_raw}' (Size: {os.path.getsize(p_raw) if os.path.exists(p_raw) else 'Not Found'} bytes)\n"
            f"  - Searched '{p_dl}' (Size: {os.path.getsize(p_dl) if os.path.exists(p_dl) else 'Not Found'} bytes)"
        )
    
    print(f"Loading '{filename}' from {target} ({os.path.getsize(target):,} bytes)...")
    try:
        return pd.read_csv(target)
    except Exception as e:
        try:
            return pd.read_csv(target, encoding='latin1')
        except Exception as e2:
            raise RuntimeError(f"Failed to parse CSV file '{target}': {e2}")

# 1. Clean Flipkart Mobiles
df_flipkart = load_dataset("Flipkart_Mobiles.csv")
print(f"Flipkart initial shape: {df_flipkart.shape}")

# Deduplicate
initial_len = len(df_flipkart)
df_flipkart = df_flipkart.drop_duplicates().copy()
dedup_count = initial_len - len(df_flipkart)
print(f"Removed {dedup_count} exact duplicate rows from Flipkart.")

# Standardize Brand
df_flipkart['Brand_Clean'] = df_flipkart['Brand'].astype(str).str.strip().str.upper()

# Parse Memory & Storage to integers
df_flipkart['Memory_GB'] = df_flipkart['Memory'].astype(str).str.extract(r'(\d+)').astype(float)
df_flipkart['Storage_GB'] = df_flipkart['Storage'].astype(str).str.extract(r'(\d+)').astype(float)

# Price calculations
df_flipkart['Discount_Amount'] = df_flipkart['Original Price'] - df_flipkart['Selling Price']
df_flipkart['Discount_Pct'] = np.where(
    df_flipkart['Original Price'] > 0,
    ((df_flipkart['Discount_Amount'] / df_flipkart['Original Price']) * 100).round(2),
    0.0
)

# Save Flipkart Cleaned
flipkart_out = os.path.join(processed_dir, "flipkart_mobiles_clean.csv")
df_flipkart.to_csv(flipkart_out, index=False)
print(f"Saved cleaned Flipkart data to {flipkart_out} (Shape: {df_flipkart.shape})")

# 2. Clean Amazon Items (20191226-items.csv)
df_items = load_dataset("20191226-items.csv")
print(f"Amazon Items initial shape: {df_items.shape}")

# Replace 0.0 prices with NaN
df_items['price_clean'] = df_items['price'].replace(0.0, np.nan)
df_items['originalPrice_clean'] = df_items['originalPrice'].replace(0.0, np.nan)
df_items['brand_clean'] = df_items['brand'].astype(str).str.strip().str.upper().replace('NAN', np.nan)

items_out = os.path.join(processed_dir, "amazon_items_clean.csv")
df_items.to_csv(items_out, index=False)
print(f"Saved cleaned Amazon Items to {items_out} (Shape: {df_items.shape})")

# 3. Clean Mobile Reviews Sentiment
df_sentiment = load_dataset("Mobile Reviews Sentiment.csv")
print(f"Mobile Reviews initial shape: {df_sentiment.shape}")

# Standardize brand and dates
df_sentiment['brand_clean'] = df_sentiment['brand'].astype(str).str.strip().str.upper()
df_sentiment['review_date'] = pd.to_datetime(df_sentiment['review_date'], errors='coerce')
df_sentiment['year_month'] = df_sentiment['review_date'].dt.to_period('M').astype(str)

# Numerical sentiment score mapping: Positive = 1, Neutral = 0, Negative = -1
sentiment_map = {'Positive': 1, 'Neutral': 0, 'Negative': -1}
df_sentiment['sentiment_score'] = df_sentiment['sentiment'].map(sentiment_map).fillna(0).astype(int)

# Composite Aspect Average Rating
aspect_cols = ['battery_life_rating', 'camera_rating', 'performance_rating', 'design_rating', 'display_rating']
df_sentiment['overall_aspect_avg'] = df_sentiment[aspect_cols].mean(axis=1).round(2)

reviews_out = os.path.join(processed_dir, "mobile_reviews_clean.csv")
df_sentiment.to_csv(reviews_out, index=False)
print(f"Saved cleaned Mobile Reviews to {reviews_out} (Shape: {df_sentiment.shape})")

# 4. Clean Smartphones (Technical Specs)
df_smartphones = load_dataset("smartphones.csv")
print(f"Smartphones initial shape: {df_smartphones.shape}")

df_smartphones['brand_clean'] = df_smartphones['smartphone_brand'].astype(str).str.strip().str.upper()
df_smartphones['memory_card_supported'] = df_smartphones['memory_card_supported'].fillna(False).astype(bool)
df_smartphones['memory_card_type'] = df_smartphones['memory_card_type'].fillna('None').astype(str)

# Impute front camera MP with median per rear camera count or overall median
front_mp_median = df_smartphones['front_camera_main_mp'].median()
df_smartphones['front_camera_main_mp_clean'] = df_smartphones['front_camera_main_mp'].fillna(front_mp_median)

smartphones_out = os.path.join(processed_dir, "smartphones_clean.csv")
df_smartphones.to_csv(smartphones_out, index=False)
print(f"Saved cleaned Smartphones data to {smartphones_out} (Shape: {df_smartphones.shape})")

# 5. Build Product Master Table (dim_product)
print("Building Product Master Table (dim_product)...")
df_master = df_smartphones.copy()
df_master.insert(0, 'product_id', [f"PROD_{i+1:04d}" for i in range(len(df_master))])

dim_product_out = os.path.join(processed_dir, "dim_product.csv")
df_master.to_csv(dim_product_out, index=False)
print(f"Saved dim_product Master Table to {dim_product_out} ({len(df_master)} products)")

print("Stage 2 Data Cleaning execution completed successfully!")
