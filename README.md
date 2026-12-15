# Credit Default Risk Scoring Pipeline — DSC LOGIKA UI 2026

[![Competition](https://img.shields.io/badge/Competition-DSC%20LOGIKA%20UI%202026-10B981?style=for-the-badge)](https://github.com/dzakysaswitra/logika-ui-2026-credit-scoring)
[![Team](https://img.shields.io/badge/Team-Bigdons%20(DSC0057)-0F172A?style=for-the-badge)](https://github.com/dzakysaswitra/logika-ui-2026-credit-scoring)
[![Python](https://img.shields.io/badge/Python-LightGBM%20%7C%20XGBoost%20%7C%20Sklearn-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Metric](https://img.shields.io/badge/OOF%20KS-%E2%89%A5%200.5270+-F59E0B?style=for-the-badge)](#model-architecture--ensemble-design)

End-to-end **Credit Default Risk Scoring** pipeline developed by **Team Bigdons (`DSC0057`)** — *Dzaky Saswitra, Ahmad Jundi, and Hatta Matahari* — for **Data Science Competition (DSC) LOGIKA UI 2026** (Universitas Indonesia).

The solution models default probability across **30,000 test loan applications** (default prior **13.58%**) by combining multi-table behavioral feature engineering (**1,026** leak-free features), a **Quad-Engine Multi-Seed Bagging** ensemble, and **Direct Simplex Kolmogorov-Smirnov (KS) Optimization**.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/dzakysaswitra/logika-ui-2026-credit-scoring/main/assets/pipeline_architecture_light.svg" />
  <picture>
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/dzakysaswitra/logika-ui-2026-credit-scoring/main/assets/pipeline_architecture_light.svg" />
  <img src="./assets/pipeline_architecture.svg" alt="Quad-Engine Credit Scoring Architecture" />
</picture>
</picture>

---

## Key Methodological Highlights

1. **Strict Temporal Cutoff & Zero-Leakage Feature Engineering (1,026 Pure Features)**
   - Every historical record across `previous_applications`, credit bureau logs, repayment histories, and e-commerce transactions is strictly filtered by `decision_datetime < application_cutoff` to eliminate look-ahead bias.
   - **New-to-Bank (NTB) Alternative Data Signal**: Engineered `ec_spend_velocity_30_180` achieving standalone **Univariate KS = 0.185** on the ~30% thin-file / NTB applicants lacking prior bank history.
   - **Behavioral Delinquency & Rejection Streaks**: Computed `rep_streak_30_max` & `rep_streak_60_max` (**KS = 0.265** via vectorized NumPy loops) alongside `pa_rejection_ratio` and `pa_max_consecutive_rej` (**KS = 0.098**), while preserving clean NTB missingness on `rep_compliance_rate`.
   - **Financial Stress Ratios**: Constructed `stress_multiplier` (rank `#1` feature by LightGBM gain share), `luxury_spending_vs_bureau`, and `rate_spread_bureau`.

2. **Quad-Engine Multi-Seed Bagging (Zero Fold-Leakage)**
   - All four model families share an identical locked `StratifiedKFold` partition so out-of-fold (OOF) predictions can be blended without fold leakage:

| Engine | Model Family | Role in Ensemble | Blend Weight |
| :--- | :--- | :--- | :---: |
| **Engine 1** | **LightGBM Shallow** (`num_leaves=7`, `reg_lambda=30`, `colsample=0.30`) | Core low-variance generalization pillar | ~80.6% |
| **Engine 2** | **Quantile Logistic Regression** (`n_quantiles=200`, `C=0.003`) | Parametric linear probability smoother | ~14.1% |
| **Engine 3** | **LightGBM Deep** (`num_leaves=15`, `reg_lambda=15`, `colsample=0.45`) | Captures secondary non-linear interactions | ~3.1% |
| **Engine 4** | **XGBoost Hist** (`max_depth=4`, `reg_lambda=15`, `subsample=0.80`) | Orthogonal tree split diversity | ~2.2% |

3. **Direct Simplex KS Optimizer & Zero-Tie Monotonic Calibration**
   - Combines **5,000 Dirichlet simplex samples** with **Local Greedy Coordinate Step Descent** (`Δ = 0.005`) directly targeting the competition's Kolmogorov-Smirnov (KS) statistic, reaching **OOF KS ≥ 0.5270+** (**Mean Fold KS ≥ 0.5285+**).
   - Final rank-to-probability monotonic calibration guarantees exact target prior alignment (`13.5814%`) and **0 ties** across all 30,000 test predictions.

---

## Top Feature Gain Importance

Extracted from the LightGBM gain audit (`results/top_100_features_v8v10.csv`), highlighting that financial stress, exponentially weighted repayment delinquency, and credit bureau z-scores dominate default discrimination:

![Top 15 Feature Gain Importance](./assets/top15_feature_importance.png)

| Rank | Feature | Gain Importance | Gain Share (%) | Behavioral Signal |
| :---: | :--- | ---: | ---: | :--- |
| 1 | `stress_multiplier` | 16,893.61 | **8.08%** | Composite debt-service & liquidity stress ratio |
| 2 | `pew240_r_shr` | 9,763.07 | **4.67%** | Exponentially weighted 240-day repayment share |
| 3 | `ball_z_mean` | 8,476.40 | **4.05%** | Standardized balance pressure across accounts |
| 4 | `rp_dpd1_mean` | 7,601.95 | **3.63%** | Mean days-past-due (DPD ≥ 1) repayment delinquency |
| 5 | `pew240_r` | 6,206.44 | **2.97%** | Recent 240-day exponentially weighted repayment ratio |
| 6 | `rp730_dpd1_mean` | 5,935.53 | **2.84%** | Long-horizon 2-year delinquency rate |
| 7 | `burst_o_90` | 5,588.45 | **2.67%** | 90-day origination burst velocity |
| 8 | `rp_ew365_dpd1` | 5,559.23 | **2.66%** | 365-day exponentially weighted DPD indicator |

---

## Repository Structure

```text
logika-ui-2026-credit-scoring/
├── assets/
│   ├── pipeline_architecture.svg      # End-to-end Quad-Engine + KS Optimizer diagram
│   └── top15_feature_importance.png   # Top 15 features by LightGBM gain share
├── notebooks/
│   └── DSC0057_Bigdons_V39_Pipeline.ipynb   # Full reproducible V39 modeling pipeline
├── results/
│   └── top_100_features_v8v10.csv     # Ranked top-100 feature gain audit
├── requirements.txt
└── README.md
```

> **Data Availability Note:** Competition raw CSV tables (`train_applications`, `test_applications`, `previous_applications`, `customer_profiles`, credit bureau, and e-commerce logs) are excluded from this repository in accordance with DSC LOGIKA UI 2026 competition rules. Place the competition dataset files in a local `data/` or Kaggle `/kaggle/input/` directory to execute the notebook end-to-end.

---

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook notebooks/DSC0057_Bigdons_V39_Pipeline.ipynb
```
