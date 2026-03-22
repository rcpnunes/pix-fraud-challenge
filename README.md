# Pix Fraud Challenge

A machine learning project for detecting fraudulent Pix transactions (Brazilian instant payment system). Built as an end-to-end pipeline covering data ingestion, exploratory analysis, cleaning, feature engineering, modeling, and cross-dataset validation.

## Overview

This project tackles a binary classification problem: given a Pix transaction and its context, predict whether it is fraudulent. The dataset is synthetically generated to simulate real-world fraud patterns, including class imbalance (~3% fraud rate), data quality issues, and multi-organization structure.

**Key results:**
- Best model: Logistic Regression with ROC-AUC of **0.781**
- Pipeline integrity confirmed: V1-trained model applied to V2 dataset with only **-0.009 AUC drop**
- Business tradeoff analysis: at optimal threshold, the model catches **66% of fraud** with a 10:1 false positive ratio

## Project Structure

```
pix-fraud-challenge/
├── data/                        # Dataset files (not tracked in git)
├── notebooks/
│   ├── plots/                   # Generated visualizations
│   ├── 01_eda.ipynb             # Exploratory data analysis
│   ├── 02_cleaning_features.ipynb   # Data cleaning & feature engineering
│   ├── 03_modeling.ipynb        # Model training, tuning & evaluation
│   └── 04_v2_validation.ipynb   # Pipeline integrity test with V2 dataset
├── src/
│   ├── __init__.py
│   ├── cleaning.py              # Reusable data cleaning functions
│   ├── features.py              # Feature engineering pipeline
│   └── evaluation.py            # Model evaluation & comparison utilities
├── .gitignore
├── requirements.txt
└── README.md
```

## Datasets

Two versions of the dataset are hosted on Kaggle:

| Version | Rows | Period | Purpose |
|---------|------|--------|---------|
| [V1](https://www.kaggle.com/datasets/raphaelnunes/pix-fraud-challenge-v1) | ~75,000 | 2023–2024 | Training and evaluation |
| [V2](https://www.kaggle.com/datasets/raphaelnunes/pix-fraud-challenge-v2) | ~400,000 | 2023–2025 | Pipeline integrity validation |

Both datasets share the same schema (13 columns) and contain intentional data quality issues. V2 includes an additional issue (nulls in `pix_key_type`) not present in V1, designed to test pipeline robustness.

### Schema

| Column | Type | Description |
|--------|------|-------------|
| `transaction_id` | string | Unique transaction identifier |
| `org_id` | string | Organization ID (format: TN-XXXXXXXX-XXXX) |
| `account_id` | int | 7-digit account identifier, sequential within each org |
| `transaction_datetime` | datetime | Timestamp of the transaction |
| `transaction_amount` | float | Transaction value in BRL |
| `pix_key_type` | string | Pix key type: cpf, email, telefone, aleatoria |
| `account_age_days` | int | Account age in days at time of transaction |
| `account_state` | string | Brazilian state code of the account holder |
| `account_device` | string | Device used: mobile, desktop, tablet |
| `account_transactions_last_24h` | int | Transaction count from this account in last 24 hours |
| `account_avg_transaction_amount` | float | Historical average transaction amount for this account |
| `internal_code` | string | Internal system reference (no predictive value) |
| `is_fraud` | int | Target variable (0 = legitimate, 1 = fraud) |

## Setup

### Prerequisites

- Python 3.9+
- Kaggle account with API token configured

### Installation

```bash
git clone https://github.com/rcpnunes/pix-fraud-challenge.git
cd pix-fraud-challenge
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

### Kaggle API Setup

1. Go to [kaggle.com/settings](https://www.kaggle.com/settings) → API → Create New Token
2. Place the downloaded `kaggle.json` in `~/.kaggle/` (Linux/Mac) or `%USERPROFILE%\.kaggle\` (Windows)

The notebooks will automatically download the datasets via the Kaggle API on first run.

## How to Run

Execute the notebooks in order — each one saves artifacts consumed by the next:

```
01_eda.ipynb                → Exploration and visual analysis
02_cleaning_features.ipynb  → Cleaning pipeline + feature engineering → saves processed data
03_modeling.ipynb            → Model training and evaluation → saves trained models
04_v2_validation.ipynb      → Loads V2 data + V1 models → validates pipeline integrity
```

## Approach

### Exploratory Data Analysis

Identified key data quality issues (duplicates, negative values, inconsistent state encoding, nulls) and discovered fraud signals across multiple dimensions:

- **Pix key type**: "aleatoria" (random) keys show ~11% fraud rate — 4x the overall average
- **Time of day**: late-night transactions (0h–5h) have elevated fraud incidence
- **Account age**: newer accounts (< 30 days) are disproportionately involved in fraud
- **Device**: desktop transactions show higher fraud rate than mobile
- **Transaction frequency**: accounts with 7+ transactions in 24h show increased risk

### Data Cleaning

All cleaning is implemented as reusable functions in `src/cleaning.py`:

- Removed exact duplicates (~0.4%)
- Corrected negative transaction amounts and account ages (absolute value)
- Standardized state codes (strip, uppercase, remove punctuation, replace placeholders)
- Filled nulls with "unknown" category (preserves missingness as potential signal)

### Feature Engineering

Engineered features implemented in `src/features.py`:

| Feature | Rationale |
|---------|-----------|
| `transaction_hour` | Captures temporal fraud patterns |
| `is_night` | Binary flag for high-risk midnight–5am window |
| `is_weekend` | Weekend vs weekday behavioral differences |
| `amount_ratio` | Transaction amount relative to account average — detects anomalous transactions |
| `is_new_account` | Flag for accounts under 30 days — high-risk cohort |
| `log_transaction_amount` | Reduces skewness for linear models |

Dropped `transaction_id`, `internal_code` (no predictive value), and `transaction_datetime` (replaced by derived features).

### Modeling

| Model | ROC-AUC | PR-AUC |
|-------|---------|--------|
| Logistic Regression (balanced) | **0.781** | **0.118** |
| XGBoost (default) | 0.751 | 0.099 |
| XGBoost (tuned) | 0.771 | 0.114 |

Logistic Regression outperformed XGBoost, indicating largely linear relationships between features and fraud. Feature importance analysis confirms `pix_key_type` as the dominant predictor, followed by `account_device` and `amount_ratio`.

### Threshold Optimization

At optimal F1 threshold (0.49):
- **Precision**: 9% — for every fraud caught, ~10 legitimate transactions are flagged
- **Recall**: 66% — catches two-thirds of all fraud
- **Business interpretation**: the right threshold depends on the cost of missed fraud vs. customer friction from false positives — this is a business decision, not a purely technical one

### V2 Pipeline Validation

V1-trained models applied to V2 with no code changes:

| Model | V1 ROC-AUC | V2 ROC-AUC | Delta |
|-------|------------|------------|-------|
| Logistic Regression | 0.781 | 0.772 | -0.009 |
| XGBoost (tuned) | 0.771 | 0.763 | -0.009 |

The minimal performance drop confirms the pipeline handles increased volume, extended time ranges, and new data quality issues without degradation.

## Tech Stack

- **Python**: pandas, numpy, scikit-learn, xgboost
- **Visualization**: matplotlib, seaborn
- **Data generation**: faker
- **Data source**: Kaggle API
- **Version control**: Git

## License

This project is provided under the MIT License. The datasets are synthetic and contain no real transaction data.
