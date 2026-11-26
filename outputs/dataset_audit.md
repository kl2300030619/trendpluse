# Dataset Audit

## 1. Dataset Overview

This dataset audit provides a rigorous, empirical examination of the four raw CSV files available for **TrendPulse** ("Real-Time Social Signals for E-Commerce Trend Detection and Demand Forecasting"). All metrics and findings reported below are derived directly from inspecting the actual underlying dataset files.

The four analyzed datasets are:

1. **`20191226-items.csv`**: An e-commerce product catalog extracted from Amazon (snapshot date: December 26, 2019). It contains Amazon Standard Identification Numbers (ASIN), brand labels, unstructured product titles, item image URLs, customer ratings, review page URLs, total review counts, current prices, and original list prices (in USD).
2. **`Flipkart_Mobiles.csv`**: An e-commerce mobile product catalog from Flipkart (India platform). It contains brand names, product model designations, color variants, RAM/memory specifications, ROM/storage specifications, customer ratings, selling prices (in INR), and original list prices (in INR).
3. **`Mobile Reviews Sentiment.csv`**: A granular consumer review and sentiment dataset containing 50,000 records across multiple global platforms (Amazon, Flipkart, etc.). It includes review IDs, customer demographic fields (name, age, country, language), brand, model, pricing across local currencies and USD conversions, overall ratings, aspect-level feature ratings (battery, camera, performance, design, display), full text reviews, pre-labeled sentiments, review dates (spanning 2021 to 2024), purchase verification status, review metadata (length, word count, helpful votes), and platform source labels.
4. **`smartphones.csv`**: A rich technical product specification dataset containing 758 smartphone models. It provides hardware and software specifications including brand (`smartphone_brand`), full model name, market price in INR, aggregate quality/rating score (`rating_score`), processor specs (name, brand, core count, clock speed), memory (RAM, internal storage), connectivity features (5G, NFC, IR blaster), display characteristics (size, resolution width/height, refresh rate), battery capacity (mAh) and charging specs (fast charging boolean, wattage), rear and front camera counts and megapixel ratings, operating system name, and memory card expansion support.

---

## 2. Dataset Dimensions

| Dataset Name | File Size | Row Count | Column Count | Primary Entity |
| :--- | :--- | :--- | :--- | :--- |
| **`20191226-items.csv`** | 230.9 KB | 720 | 10 | Amazon Product Catalog Listing |
| **`Flipkart_Mobiles.csv`** | 168.7 KB | 3,114 | 8 | Flipkart Mobile Product Catalog Listing |
| **`Mobile Reviews Sentiment.csv`** | 10.1 MB | 50,000 | 25 | Individual Consumer Product Review |
| **`smartphones.csv`** | 127.4 KB | 758 | 27 | Technical Product Specifications |

---

## 3. Column Analysis

### 3.1. `20191226-items.csv` (10 Columns)
* `asin`: Amazon Standard Identification Number (Unique Product Key)
* `brand`: Manufacturer brand name
* `title`: Full product listing title text
* `url`: Direct Amazon product page link
* `image`: Product image thumbnail URL
* `rating`: Average customer star rating (1.0 to 5.0)
* `reviewUrl`: Direct link to product reviews page
* `totalReviews`: Total count of customer reviews submitted for the item
* `price`: Current selling price in USD
* `originalPrice`: Original list price in USD

### 3.2. `Flipkart_Mobiles.csv` (8 Columns)
* `Brand`: Manufacturer brand name
* `Model`: Product model series / name
* `Color`: Product exterior color variant
* `Memory`: Random Access Memory (RAM) capacity (e.g., '4 GB')
* `Storage`: Internal storage (ROM) capacity (e.g., '64 GB')
* `Rating`: Aggregate customer rating on Flipkart (2.3 to 5.0)
* `Selling Price`: Final discounted selling price in INR
* `Original Price`: Manufacturer maximum retail price (MRP) in INR

### 3.3. `Mobile Reviews Sentiment.csv` (25 Columns)
* `review_id`: Unique review record identifier (1 to 50,000)
* `customer_name`: Name of reviewer
* `age`: Age of reviewer (18 to 65)
* `brand`: Smartphone manufacturer brand
* `model`: Smartphone product model name
* `price_usd`: Standardized product price in USD
* `price_local`: Local currency price formatted string
* `currency`: Currency code (INR, USD, BRL, EUR, GBP, CAD, AUD, JPY)
* `exchange_rate_to_usd`: Exchange rate conversion factor to USD
* `rating`: Star rating given in review (1 to 5)
* `review_text`: Textual body of customer review
* `sentiment`: Pre-classified sentiment label (`Positive`, `Negative`, `Neutral`)
* `country`: Geographic origin of reviewer (8 countries)
* `language`: Review language (4 languages)
* `review_date`: Timestamp date of review posting (`YYYY-MM-DD`)
* `verified_purchase`: Boolean flag indicating verified buyer status
* `battery_life_rating`: Aspect rating for battery performance (1 to 5)
* `camera_rating`: Aspect rating for camera quality (1 to 5)
* `performance_rating`: Aspect rating for speed and processing (1 to 5)
* `design_rating`: Aspect rating for build and aesthetics (1 to 5)
* `display_rating`: Aspect rating for screen quality (1 to 5)
* `review_length`: Total character count of review text
* `word_count`: Total word count of review text
* `helpful_votes`: Count of community helpfulness votes
* `source`: E-commerce platform source (`Amazon`, `Flipkart`, etc.)

### 3.4. `smartphones.csv` (27 Columns)
* `smartphone_brand`: Manufacturer brand name
* `model`: Complete product model identifier string
* `price_inr`: Market price in INR
* `rating_score`: Overall product quality score (37 to 97)
* `processor_name`: System-on-Chip / processor name
* `processor_brand`: Chip manufacturer (e.g., Snapdragon, MediaTek, Apple)
* `core_count`: CPU core count
* `clock_speed_ghz`: Maximum processor clock speed in GHz
* `ram_gb`: RAM capacity in GB
* `storage_gb`: Internal storage capacity in GB
* `has_5g`: Boolean flag for 5G network support
* `has_nfc`: Boolean flag for Near Field Communication support
* `has_ir_blaster`: Boolean flag for Infrared Blaster support
* `display_inches`: Screen diagonal size in inches
* `res_width_px`: Display horizontal resolution in pixels
* `res_height_px`: Display vertical resolution in pixels
* `refresh_rate_hz`: Display refresh rate in Hz (60, 90, 120, 144, 165)
* `battery_mah`: Battery capacity in milliampere-hours
* `fast_charging`: Boolean flag for fast charging support
* `charging_watt`: Fast charging power in Watts
* `rear_camera_count`: Number of rear camera sensors
* `front_camera_count`: Number of front camera sensors
* `rear_camera_main_mp`: Megapixel rating of primary rear sensor
* `front_camera_main_mp`: Megapixel rating of primary front sensor
* `os_name`: Operating system (Android, iOS)
* `memory_card_supported`: Boolean flag for microSD expansion support
* `memory_card_type`: Type of memory expansion slot

---

## 4. Data Types

| Dataset | Column Name | Pandas Data Type | Logical Type |
| :--- | :--- | :--- | :--- |
| `20191226-items.csv` | `asin` | `object` | String (Identifier) |
| `20191226-items.csv` | `brand` | `object` | Categorical String |
| `20191226-items.csv` | `title` | `object` | Text String |
| `20191226-items.csv` | `url` | `object` | URL String |
| `20191226-items.csv` | `image` | `object` | URL String |
| `20191226-items.csv` | `rating` | `float64` | Continuous Float |
| `20191226-items.csv` | `reviewUrl` | `object` | URL String |
| `20191226-items.csv` | `totalReviews` | `int64` | Discrete Integer |
| `20191226-items.csv` | `price` | `float64` | Continuous Float |
| `20191226-items.csv` | `originalPrice` | `float64` | Continuous Float |
| `Flipkart_Mobiles.csv` | `Brand` | `object` | Categorical String |
| `Flipkart_Mobiles.csv` | `Model` | `object` | String |
| `Flipkart_Mobiles.csv` | `Color` | `object` | Categorical String |
| `Flipkart_Mobiles.csv` | `Memory` | `object` | Categorical String |
| `Flipkart_Mobiles.csv` | `Storage` | `object` | Categorical String |
| `Flipkart_Mobiles.csv` | `Rating` | `float64` | Continuous Float |
| `Flipkart_Mobiles.csv` | `Selling Price` | `int64` | Discrete Integer |
| `Flipkart_Mobiles.csv` | `Original Price` | `int64` | Discrete Integer |
| `Mobile Reviews Sentiment.csv` | `review_id` | `int64` | Primary Key Integer |
| `Mobile Reviews Sentiment.csv` | `customer_name` | `object` | Text String |
| `Mobile Reviews Sentiment.csv` | `age` | `int64` | Discrete Integer |
| `Mobile Reviews Sentiment.csv` | `brand` | `object` | Categorical String |
| `Mobile Reviews Sentiment.csv` | `model` | `object` | Categorical String |
| `Mobile Reviews Sentiment.csv` | `price_usd` | `float64` | Continuous Float |
| `Mobile Reviews Sentiment.csv` | `price_local` | `object` | Formatted String |
| `Mobile Reviews Sentiment.csv` | `currency` | `object` | Categorical String |
| `Mobile Reviews Sentiment.csv` | `exchange_rate_to_usd` | `float64` | Continuous Float |
| `Mobile Reviews Sentiment.csv` | `rating` | `int64` | Discrete Ordinal Integer |
| `Mobile Reviews Sentiment.csv` | `review_text` | `object` | Text String |
| `Mobile Reviews Sentiment.csv` | `sentiment` | `object` | Categorical String |
| `Mobile Reviews Sentiment.csv` | `country` | `object` | Categorical String |
| `Mobile Reviews Sentiment.csv` | `language` | `object` | Categorical String |
| `Mobile Reviews Sentiment.csv` | `review_date` | `object` | Date String (`YYYY-MM-DD`) |
| `Mobile Reviews Sentiment.csv` | `verified_purchase` | `bool` | Boolean |
| `Mobile Reviews Sentiment.csv` | `battery_life_rating` .. `display_rating` | `int64` | Discrete Ordinal Integer |
| `Mobile Reviews Sentiment.csv` | `review_length` / `word_count` / `helpful_votes` | `int64` | Discrete Integer |
| `Mobile Reviews Sentiment.csv` | `source` | `object` | Categorical String |
| `smartphones.csv` | `smartphone_brand` | `object` | Categorical String |
| `smartphones.csv` | `model` | `object` | String |
| `smartphones.csv` | `price_inr` | `int64` | Discrete Integer |
| `smartphones.csv` | `rating_score` | `int64` | Discrete Integer |
| `smartphones.csv` | `processor_name` / `processor_brand` | `object` | Categorical String |
| `smartphones.csv` | `core_count` | `int64` | Discrete Integer |
| `smartphones.csv` | `clock_speed_ghz` / `display_inches` / `charging_watt` | `float64` | Continuous Float |
| `smartphones.csv` | `ram_gb` / `storage_gb` / `battery_mah` | `int64` | Discrete Integer |
| `smartphones.csv` | `has_5g` / `has_nfc` / `has_ir_blaster` / `fast_charging` | `bool` | Boolean |
| `smartphones.csv` | `res_width_px` / `res_height_px` / `refresh_rate_hz` | `int64` | Discrete Integer |
| `smartphones.csv` | `rear_camera_count` / `front_camera_count` | `int64` | Discrete Integer |
| `smartphones.csv` | `rear_camera_main_mp` / `front_camera_main_mp` | `float64` | Continuous Float |
| `smartphones.csv` | `os_name` | `object` | Categorical String |
| `smartphones.csv` | `memory_card_supported` / `memory_card_type` | `object` | Boolean / String |

---

## 5. Missing Values

### 5.1. Summary Table of Missing Values

| Dataset | Column Name | Missing Count | Missing Percentage (%) | Impact & Observation |
| :--- | :--- | :--- | :--- | :--- |
| `20191226-items.csv` | `brand` | 4 | 0.56% | Minor missing brand metadata |
| `20191226-items.csv` | `price` | 0 (Explicit NaN) | 0.00% | **454 rows (63.06%) contain `0.0` price values** (implicit missing data) |
| `20191226-items.csv` | `originalPrice` | 0 (Explicit NaN) | 0.00% | **624 rows (86.67%) contain `0.0` originalPrice values** (implicit missing data) |
| `Flipkart_Mobiles.csv` | `Rating` | 144 | 4.62% | Products with no ratings yet on platform |
| `Flipkart_Mobiles.csv` | `Memory` | 43 | 1.38% | Unspecified RAM capacity |
| `Flipkart_Mobiles.csv` | `Storage` | 39 | 1.25% | Unspecified internal storage capacity |
| `Mobile Reviews Sentiment.csv` | *All 25 columns* | 0 | 0.00% | Fully populated dataset (synthetic complete) |
| `smartphones.csv` | `front_camera_main_mp` | 5 | 0.66% | Phones without front camera specifications |
| `smartphones.csv` | `memory_card_supported` | 207 | 27.31% | Unreported microSD expansion support |
| `smartphones.csv` | `memory_card_type` | 207 | 27.31% | Unreported microSD slot type |

---

## 6. Duplicate Records

* **`20191226-items.csv`**: **0 duplicate rows** (0.00%). All 720 rows feature unique ASIN values.
* **`Flipkart_Mobiles.csv`**: **108 duplicate rows** (3.47%). These are exact row copies across all 8 attributes (Brand, Model, Color, Memory, Storage, Rating, Selling Price, Original Price).
* **`Mobile Reviews Sentiment.csv`**: **0 duplicate rows** (0.00%) based on unique `review_id` values (1 to 50,000). However, **only 110 unique `review_text` strings exist across all 50,000 records**, indicating that review text was synthesized using repeating string templates.
* **`smartphones.csv`**: **0 duplicate rows** (0.00%). All 758 records are unique model configurations.

---

## 7. Product Identification

Across all four datasets, candidate product identifiers vary significantly in structure and standardization:

1. **`20191226-items.csv`**: Contains an explicit standard product identifier: `asin` (Amazon Standard Identification Number, e.g., `B0000SX2UC`). Product title (`title`) is an unstructured string containing brand, model, carrier, and feature keywords.
2. **`Flipkart_Mobiles.csv`**: Lacks an explicit unique product ID. Products are identified via a composite tuple of categorical fields: `(Brand, Model, Color, Memory, Storage)`.
3. **`Mobile Reviews Sentiment.csv`**: Lacks a unique product SKU/ID. Products are identified by coarse high-level `brand` (7 unique) and `model` strings (22 unique).
4. **`smartphones.csv`**: Lacks a standardized product ID. Identified by `smartphone_brand` (26 unique) and `model` (758 unique detailed text descriptions).

---

## 8. Product Matching Possibilities

### Step 1: Conceptual Standardization & Normalization Requirements
* **Brand Normalization**: Brand strings exhibit case variations and name formatting differences across datasets (e.g., `APPLE` vs `Apple`, `GOOGLE PIXEL` vs `Google` vs `GOOGLE`, `MOTOROLA` vs `Motorola`). Standardizing brand names to uppercase stripped strings is required.
* **Model String Cleaning**: Model text varies in granularity. `smartphones.csv` embeds memory configurations into the model string (e.g., `Lava Shark 5G (4GB RAM + 128GB)`), whereas `Flipkart_Mobiles.csv` separates memory into distinct columns (`Model: A53`, `Memory: 4 GB`, `Storage: 64 GB`). `20191226-items.csv` embeds carrier details (e.g., `Sprint PCS Phone w/ Voice...`).

### Step 2: Exact Brand + Model Matches
Matching between `Mobile Reviews Sentiment.csv` and `smartphones.csv` / `Flipkart_Mobiles.csv` can yield exact matches for high-volume flagship models after brand and model normalization.
* *Examples of candidate exact matches*:
  * `SAMSUNG` + `GALAXY S24`
  * `APPLE` + `IPHONE 15 PRO`
  * `ONEPLUS` + `ONEPLUS 12`
  * `REALME` + `REALME 12 PRO`

### Step 3: Possible Name-Based Matches (Formatting Differences)
* *Example*:
  * `smartphones.csv`: `smartphone_brand: Vivo`, `model: Vivo Y19s 5G`
  * `Flipkart_Mobiles.csv`: `Brand: Vivo`, `Model: Y19s 5G`, `Memory: 4 GB`, `Storage: 128 GB`
  * *Reason*: The brand string prefix `Vivo` is omitted in Flipkart's `Model` column but present in `smartphones.csv`.

### Step 4: Fuzzy Matching Analysis & Manual Validation Requirements

> [!WARNING]
> Fuzzy matching MUST NOT be accepted automatically. All fuzzy match candidates must be logged with confidence scores and flagged for manual or rule-based verification.

* **Candidate Match 1**:
  * Dataset A (`smartphones.csv`): `Motorola Moto G67 Power 5G`
  * Dataset B (`Mobile Reviews Sentiment.csv`): `brand: Motorola`, `model: Moto G Power`
  * *Reason*: Partial sub-string overlap on "Moto G Power".
  * *Uncertainty/Confidence*: **Medium (65%)**. `Moto G Power` in Sentiment data could refer to an older LTE model rather than `Moto G67 Power 5G`.
  * *Requirement*: Requires manual validation of release year and tech specs.
* **Candidate Match 2**:
  * Dataset A (`20191226-items.csv`): `title: Motorola i335 Cell Phone Boost Mobile`
  * Dataset B (`smartphones.csv`): No match found.
  * *Reason*: `20191226-items.csv` features legacy feature phones from 2005-2019, whereas `smartphones.csv` contains modern 2023-2024 smartphone specifications.
  * *Uncertainty/Confidence*: **Low (10%)**.
  * *Requirement*: Do NOT match.

> [!NOTE]
> A unified `product_id` key will NOT be created during Stage 1. It must be generated in Stage 2 (Data Cleaning) after formal normalization and validation.

---

## 9. Dataset Roles

| Dataset | Designated Primary Role | Detailed Rationale |
| :--- | :--- | :--- |
| **`smartphones.csv`** | **A. Product Master / Specifications** | Contains the most detailed, structured hardware and software specifications (27 attributes including SoC, core count, RAM, storage, 5G, display specs, battery, cameras, OS) across 758 smartphone models. |
| **`Flipkart_Mobiles.csv`** & **`20191226-items.csv`** | **B. E-Commerce / Platform Product Information** | Provide platform catalog listings, selling prices, list prices, MRP discounts, color variants, Amazon ASINs, live product URLs, and image URLs. |
| **`Mobile Reviews Sentiment.csv`** | **C. Review / NLP / Sentiment Analysis** | Contains 50,000 review records with text reviews, pre-labeled sentiment classifications, overall ratings, and granular aspect-based ratings (battery, camera, performance, design, display). |
| **`Mobile Reviews Sentiment.csv`** & **`20191226-items.csv`** | **D. Consumer / Social-Signal Extraction** | Provide consumer engagement indicators such as review helpfulness votes, review frequency, reviewer demographics (age, country, language), and verified buyer flags. |
| **`20191226-items.csv`** & **`Mobile Reviews Sentiment.csv`** | **E. Demand or Demand-Proxy Information** | `20191226-items.csv` provides `totalReviews` (cumulative demand proxy). `Mobile Reviews Sentiment.csv` provides temporal review dates (`review_date` spanning 2021-2024) to calculate review velocity and monthly post frequency as temporal demand proxies. |
| **`Mobile Reviews Sentiment.csv`** + Catalog Datasets | **F. Product Trend Analysis** | Enables tracking of sentiment trajectories, rating dynamics, aspect satisfaction trends, and review volume changes over time across product categories. |

---

## 10. Dataset Relationships

```mermaid
erDiagram
    PRODUCT_MASTER_SMARTPHONES {
        string model PK
        string smartphone_brand
        int price_inr
        int ram_gb
        int storage_gb
        bool has_5g
        float display_inches
        int battery_mah
    }

    FLIPKART_MOBILES {
        string Model FK
        string Brand
        string Color
        string Memory
        string Storage
        int Selling_Price
        int Original_Price
        float Rating
    }

    AMAZON_ITEMS {
        string asin PK
        string brand
        string title
        float price
        int totalReviews
        float rating
    }

    MOBILE_REVIEWS_SENTIMENT {
        int review_id PK
        string model FK
        string brand
        int rating
        string review_text
        string sentiment
        date review_date
        int helpful_votes
        string source
    }

    PRODUCT_MASTER_SMARTPHONES ||--o{ FLIPKART_MOBILES : "matches via Brand + Model"
    PRODUCT_MASTER_SMARTPHONES ||--o{ MOBILE_REVIEWS_SENTIMENT : "matches via Brand + Model"
    AMAZON_ITEMS ||--o{ MOBILE_REVIEWS_SENTIMENT : "shares platform source data"
```

---

## 11. Demand/Demand-Proxy Availability

### 11.1. Available Demand Proxies
1. **Cumulative Review Volume**: `totalReviews` in `20191226-items.csv` serves as a classic e-commerce demand proxy (historical correlation between review count and sales volume).
2. **Temporal Review Velocity**: `review_date` in `Mobile Reviews Sentiment.csv` (50,000 records from 2021 to 2024) allows aggregation of review counts per model per month, serving as a time-series demand velocity proxy.
3. **Consumer Engagement / Helpfulness**: `helpful_votes` in `Mobile Reviews Sentiment.csv` measures consumer interest and validation signal per product review.
4. **Price Discounting Depth**: Ratio of `Selling Price` to `Original Price` in `Flipkart_Mobiles.csv` indicates promotional aggressiveness and clearance demand dynamics.

### 11.2. Unavailable Demand Metrics

> [!IMPORTANT]
> The available datasets DO NOT contain actual unit sales figures, order volumes, inventory levels, revenue/GMV data, search query volumes, or pageview clickstreams. All demand forecasting models must explicitly operate on **demand proxies** (review velocity and engagement signals).

---

## 12. Social-Signal Availability

### 12.1. Assessment of "Real-Time Social Signals"

> [!CAUTION]
> **CRITICAL LIMITATION**: None of the four datasets contain actual social media data (such as Twitter/X posts, Instagram reels/posts, Reddit threads, TikTok videos, social hashtags, retweet counts, or social share metrics).

1. **Review Data vs. Social Media Data**: `Mobile Reviews Sentiment.csv` contains structured e-commerce product reviews gathered from retail platforms (Amazon, Flipkart, etc.). While consumer reviews reflect post-purchase sentiment, they are NOT social media posts.
2. **Absence of Real-Time Feeds**: All datasets are static CSV files. The review dates in `Mobile Reviews Sentiment.csv` range from 2021 to 2024. There is no active live API or real-time streaming data feed.

### 12.2. Methodological Clarification for Project Scope
To maintain academic and technical integrity in TrendPulse:
* The review data will be framed as **Consumer & Review Signals** (aspect sentiment, review velocity, helpfulness engagement).
* To integrate true "Real-Time Social Signals", external live data feeds (e.g., Reddit API, Twitter API, Google Trends API) would need to be connected in future iterations.

---

## 13. Data Quality Problems

1. **Zero-Byte Placeholder File Anomaly**: Raw CSV files inside workspace path `data/raw/` were initially zero-byte placeholders; actual data resided in user's downloads location.
2. **Implicit Missing Values in Amazon Items**: `20191226-items.csv` encodes missing price values as `0.0` (454 rows with price = 0.0, 624 rows with originalPrice = 0.0). These must be treated as `NaN` during data cleaning.
3. **Duplicate Rows in Flipkart Data**: `Flipkart_Mobiles.csv` contains 108 exact duplicate rows requiring deduplication.
4. **Synthetic Review Text Repetition**: In `Mobile Reviews Sentiment.csv`, despite 50,000 unique review IDs, there are only 110 unique `review_text` strings. The dataset was generated using synthetic template repetition.
5. **High Missingness in Memory Card Specifications**: `smartphones.csv` has 27.31% missing values in `memory_card_supported` and `memory_card_type`.
6. **Unstructured Title Strings**: `20191226-items.csv` titles combine brand, model, carrier, and spec attributes into single unstructured text strings without standardized delimiters.

---

## 14. Project Limitations

1. **Static Historical Datasets**: Analysis is bound to historical static data (up to 2024) without live streaming capabilities.
2. **Proxy-Based Demand Modeling**: True unit sales data is absent; models must predict review velocity growth as a proxy for demand trends.
3. **Synthetic Sentiment Boilerplate**: The repetition of 110 review texts across 50,000 records limits complex deep learning NLP model training on diverse language nuances.
4. **Temporal Scope Disconnect**: `20191226-items.csv` represents 2019 catalog data, while `Mobile Reviews Sentiment.csv` covers 2021-2024, preventing direct temporal cross-joining between Amazon items and recent review streams.

---

## 15. Recommended Data Architecture

Based strictly on the four available datasets, the following 5-tier relational architecture is recommended:

```
[Tier 1: Product Master (smartphones.csv)]
       │
       ├─────────────────────────────────────────┐
       ▼                                         ▼
[Tier 2: E-Commerce Catalog Data]       [Tier 3: Consumer Review & Sentiment]
 (Flipkart_Mobiles.csv, 20191226-items)   (Mobile Reviews Sentiment.csv)
       │                                         │
       └────────────────────┬────────────────────┘
                            ▼
           [Tier 4: Demand-Proxy Aggregations]
            (Monthly Review Velocity, Avg Ratings, Price Discounts)
                            │
                            ▼
           [Tier 5: Aggregated Trend Features]
            (Time-Series Feature Matrix for Trend & Demand ML Models)
```

1. **Tier 1: Product Master Table (`dim_product`)**: Normalized product specs table created from `smartphones.csv` with generated surrogate key `product_id`.
2. **Tier 2: Platform / E-Commerce Table (`fact_ecommerce_catalog`)**: Stores pricing, variant colors, storage options, ASINs, and URLs mapped to `product_id`.
3. **Tier 3: Review / Consumer Signal Table (`fact_consumer_reviews`)**: Stores individual review records, aspect ratings, sentiment labels, and helpful votes mapped to `product_id`.
4. **Tier 4: Demand & Trend Proxy Table (`fact_monthly_demand_proxy`)**: Aggregates reviews into monthly time-series buckets (`product_id`, `year_month`, `monthly_review_count`, `avg_sentiment_score`, `review_growth_rate`).
5. **Tier 5: Aggregated Feature Store (`feature_trend_matrix`)**: Machine learning feature table combining hardware specs, price elasticity, sentiment momentum, and lag-based review velocity.

---

## 16. Recommended Next Step

Proceed to **Stage 2 - Data Cleaning** upon explicit approval from the project advisor/user. Stage 2 will handle missing value replacement, deduplication of Flipkart records, brand string capitalization, text extraction for product titles, and construction of the `dim_product` master schema.
