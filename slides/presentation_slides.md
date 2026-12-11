# Viva Presentation Slides — Home Credit Default Risk

## Slide 1: Title & Work Distribution
- **Title:** Leak-Free Credit Risk Prediction & Notebook-Driven Dashboard
- **Course:** Data Science (Fall 2026) — FAST-NUCES
- **Team Members & Work Distribution:**
  - `[Member 1 Name & Roll No]` — Phase 1 (Cleaning), Phase 3 (Feature Engineering), Phase 5 (Evaluation)
  - `[Member 2 Name & Roll No]` — Phase 2 (EDA & Stats), Phase 4 (Modeling), Phase 6 (Dashboard & Report)

## Slide 2: Problem Statement & Dataset Scale
- **Goal:** Predict loan repayment difficulties (`TARGET = 1`) vs. on-time repayment (`TARGET = 0`).
- **Dataset:** `application_train.csv` (`307,511 × 122`), `application_test.csv` (`48,744 × 121`).
- **Class Imbalance:** `91.93%` repaid (`0`) vs. `8.07%` default (`1`) → **11.39 : 1** ratio.

## Slide 3: Phase 1 — Data Challenges Diagnosed & Resolved
- **Missingness Taxonomy:** Structural nulls (`OWN_CAR_AGE` missing for all 202,924 non-car owners), MAR building nulls (`41` cols `>50%`), isolated MCAR (`<0.5%`).
- **Sentinel Fix:** `DAYS_EMPLOYED == 365243` (`55,374` rows, `18.01%`) flagged in `DAYS_EMPLOYED_ANOM` (`5.40%` default vs. `8.66%`) and replaced with `NaN`.
- **Negative Days & Outliers:** Converted `DAYS_*` to positive scales (`AGE_YEARS`); replaced `XNA`/`Unknown`; 99.9th-percentile Winsorization + `log1p`.
- **Anti-Leakage Split:** Stratified **70% / 15% / 15%** split *before* fitting any Winsorization caps or imputers (`0` NaNs).

## Slide 4: Phase 2 — Why Accuracy Fails & Key Risk Drivers
- **Accuracy Proof:** Trivial all-zero model gets `91.93%` accuracy with `0%` Class-1 Recall → use **ROC-AUC** & **PR-AUC**.
- **Mann-Whitney U:** `EXT_SOURCE_2` (`0.4414` vs. `0.5734`), `AGE_YEARS` (`39.06` vs. `43.46`), `YEARS_EMPLOYED` (`3.97` vs. `4.51`).
- **Chi-Square:** `OCCUPATION_TYPE` ($\chi^2 = 837.42$), `NAME_INCOME_TYPE` ($\chi^2 = 820.32$), `NAME_EDUCATION_TYPE` ($\chi^2 = 694.08$).
- **Multicollinearity:** `23` feature pairs with $|r| \ge 0.80$.

## Slide 5: Phase 3 — Domain Feature Engineering & Pipeline
- **9 Engineered Features (`src/features.py`):** `EXT_SOURCE_MEAN` ($r = -0.2201$), `EXT_SOURCE_STD` ($+0.0761$), `CREDIT_TO_GOODS_RATIO` ($+0.0668$), `ANNUITY_TO_INCOME_RATIO` ($+0.0148$), `EMPLOYED_TO_AGE_RATIO` ($-0.0504$).
- **`ColumnTransformer` (`144` features):** `StandardScaler` (85 num) + `OneHotEncoder` (14 low-card) + in-fold `TargetEncoder(cv=5)` (2 high-card).
- **Imbalance:** Cost-sensitive `class_weight='balanced'` (`0.5439` / `6.1937`) + Validation threshold tuning.

## Slide 6: Phase 4 — OLS Diagnostic & Regularized Logistic Suite
- **OLS Failure:** `11.94%` (`5,506`) predictions `< 0` (`-0.1677` min), heteroscedastic residual bands, unbounded `50×` outlier shift.
- **L2 Ridge:** Smooth coefficient shrinkage (`||beta||_2`: `1.1246 → 0.8111`).
- **L1 Lasso (`C=0.05`):** Zeroed out `19 / 144` redundant features (`13.19%` sparsity), highest linear ROC-AUC (`0.7509` Val).

## Slide 7: Phase 5 — Final Model Leaderboard (Held-Out Test, `n = 46,127`)
- **Random Forest (150 trees, depth=12):** **0.7538 Test ROC-AUC** (`0.7500 ± 0.0062` CV), best Log-Loss (`0.5585`), Brier (`0.1877`), F1 `0.298 @ t*=0.62`.
- **L1 Lasso LogReg (`C=0.05`):** **0.7529 Test ROC-AUC** (`0.7498 ± 0.0062` CV), **0.2321 Test PR-AUC**, F1 `0.297 @ t*=0.68`.
- **Vanilla & L2 Ridge LogReg:** `0.7523 Test ROC-AUC` (`0.7491 ± 0.0062` CV).
- **Decision Tree (`depth=6`):** `0.7299 Test ROC-AUC` (`0.7231 ± 0.0045` CV).

## Slide 8: Phase 5 — Odds Ratios & Error Analysis
- **Top Risk Factors (`OR > 1`):** `ORGANIZATION_TYPE` (`1.522`), `CODE_GENDER_M` (`1.415`), `CREDIT_TO_GOODS_RATIO` (`1.204`), `EXT_SOURCE_1_MISSING` (`1.131`).
- **Top Protective Factors (`OR < 1`):** `EXT_SOURCE_MEAN` (`0.687`), `EXT_SOURCE_3` (`0.762`), `Higher education` (`0.791`).
- **Error Analysis:** Missed defaults (`FN`) have `59.8%` `EXT_SOURCE_1_MISSING` and look average on surface features.

## Slide 9: Live Demo — Notebook-Driven Dashboard
- `src/dashboard.py` + `src/notebook_parser.py`
- Upload any `.ipynb` (or pick from `notebooks/`) → dynamically extracts KPIs, section outlines, plots, HTML tables, and cell walkthroughs.

## Slide 10: Takeaways & Future Work
- **Key Lesson:** Leak-free splits, missingness flags, and domain ratios (`EXT_SOURCE_MEAN`) beat raw features; threshold tuning lifts Class-1 F1.
- **Future Work:** Join auxiliary Home Credit tables (`bureau.csv`, `previous_application.csv`) and tune Gradient Boosting (`LightGBM` / `XGBoost`) to reduce `FN`s.
