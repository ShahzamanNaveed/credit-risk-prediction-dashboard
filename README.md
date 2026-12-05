# Credit Risk Prediction & Notebook-Driven Dashboard

An end-to-end, leak-free binary classification pipeline and interactive dashboard to predict loan repayment difficulties (`TARGET = 1`) vs. on-time repayment (`TARGET = 0`) using the **Home Credit Default Risk** dataset.

## Project Structure

```text
├── notebooks/        # Jupyter notebooks for all 6 project phases
├── src/              # Modular Python utilities & dashboard application
├── reports/          # Consolidated PDF report & exported figures/metrics
├── slides/           # Final presentation slides
├── data/             # Local dataset directory (gitignored)
├── requirements.txt  # Pinned Python dependencies
└── .gitignore        # Excludes raw CSVs, archives, and virtual environments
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
   - `application_train.csv` (307,511 rows × 122 columns)
   - `application_test.csv` (48,744 rows × 121 columns)
   - `HomeCredit_columns_description.csv`
2. Place the extracted files inside `data/` or `home-credit-default-risk/home-credit-default-risk/`.

## Pipeline Phases

1. **Phase 1:** Data Cleaning & Anti-Leakage Split
2. **Phase 2:** Exploratory Data Analysis (EDA) & Statistical Testing
3. **Phase 3:** Feature Engineering, Encoding & Class Imbalance Handling
4. **Phase 4:** Binary Classification Modeling (OLS Diagnostic, Logistic Regression Suite, Tree Ensembles)
5. **Phase 5:** Model Evaluation, Threshold Optimization & Explainability
6. **Phase 6:** Documentation & Notebook-Driven Dashboard

## Model Leaderboard

*(To be updated after Phase 5 evaluation.)*
