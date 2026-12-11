# Credit Risk Prediction & Notebook-Driven Dashboard

An end-to-end, leak-free binary classification pipeline and interactive Streamlit dashboard to predict loan repayment difficulties (`TARGET = 1`) vs. on-time repayment (`TARGET = 0`) using the **Home Credit Default Risk** dataset.

## Project Structure

```text
├── notebooks/
│   ├── 01_data_cleaning.ipynb             # Phase 1: Audit, anomaly fixes, anti-leakage split, cleaning
│   ├── 02_eda_statistical_testing.ipynb   # Phase 2: Imbalance proof, KDE/Mann-Whitney U, Chi2, Heatmap
│   ├── 03_feature_engineering.ipynb       # Phase 3: 9 domain ratios, ColumnTransformer, class weights
│   ├── 04_modeling.ipynb                  # Phase 4: OLS diagnostic, LogReg suite, Trees, 5-fold CV
│   └── 05_evaluation_explainability.ipynb # Phase 5: Threshold tuning, Leaderboard, ROC/PR, Odds Ratios
├── src/
│   ├── features.py                        # Reusable domain feature engineering & ColumnTransformer
│   ├── notebook_parser.py                 # Dynamic .ipynb parser & live executor
│   └── dashboard.py                       # Streamlit dashboard accepting .ipynb notebooks
├── reports/
│   ├── figures/                           # High-resolution annotated EDA & evaluation plots
│   ├── cv_results.json                    # 5-fold Stratified CV ROC-AUC scores
│   ├── model_leaderboard.csv              # Final held-out test & CV comparison table
│   └── odds_ratios.csv                    # L1 Lasso Odds Ratios
├── slides/                                # Viva presentation materials
├── data/                                  # Local raw & cleaned CSVs (gitignored)
├── models/                                # Saved .joblib pipelines (gitignored)
├── requirements.txt                       # Pinned Python dependencies
└── .gitignore                             # Excludes raw/cleaned CSVs, models, archives, and .venv
```

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Register the Jupyter kernel:**
   ```powershell
   python -m ipykernel install --user --name=ds-project --display-name="Python (DS Project)"
   ```

## Dataset Download & Placement

Raw CSV files are excluded from version control (`.gitignore`).

1. Download the Home Credit Default Risk files from Google Classroom (GCR):
   - `application_train.csv` (`307,511 × 122`)
   - `application_test.csv` (`48,744 × 121`)
   - `HomeCredit_columns_description.csv`
2. Place the extracted files inside `data/raw/` or `home-credit-default-risk/home-credit-default-risk/`.
3. Run `notebooks/01_data_cleaning.ipynb` through `notebooks/05_evaluation_explainability.ipynb` in order.

## Running the Notebook-Driven Dashboard

Launch the interactive Streamlit dashboard (which accepts any `.ipynb` upload or selects directly from `notebooks/`):

```powershell
streamlit run src/dashboard.py
```

## Model Leaderboard (5-Fold Stratified CV & Held-Out Test Set, n = 46,127)

| Model Name | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | P / R / F1 @ 0.50 | Tuned $t^*$ | P / R / F1 @ $t^*$ | Log-Loss | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (150 trees, max_depth=12, balanced)** | `0.7500 ± 0.0062` | **`0.7538`** | `0.2312` | `0.173 / 0.644 / 0.273` | `0.62` | `0.239 / 0.397 / 0.298` | **`0.5585`** | **`0.1877`** |
| **L1 Lasso Logistic Regression (C=0.05, balanced)** | `0.7498 ± 0.0062` | **`0.7529`** | **`0.2321`** | `0.164 / 0.691 / 0.265` | `0.68` | `0.241 / 0.385 / 0.297` | `0.5895` | `0.2018` |
| **Vanilla Logistic Regression (C=1e4, balanced)** | `0.7491 ± 0.0062` | `0.7523` | `0.2315` | `0.162 / 0.685 / 0.262` | `0.66` | `0.231 / 0.422 / 0.298` | `0.5899` | `0.2020` |
| **L2 Ridge Logistic Regression (C=10.0, balanced)** | `0.7491 ± 0.0062` | `0.7523` | `0.2315` | `0.162 / 0.685 / 0.262` | `0.66` | `0.231 / 0.422 / 0.298` | `0.5899` | `0.2020` |
| **Decision Tree (max_depth=6, balanced)** | `0.7231 ± 0.0045` | `0.7299` | `0.2034` | `0.163 / 0.615 / 0.258` | `0.66` | `0.216 / 0.383 / 0.276` | `0.6039` | `0.2087` |
