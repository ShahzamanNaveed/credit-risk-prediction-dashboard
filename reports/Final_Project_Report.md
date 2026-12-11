# Home Credit Default Risk — End-to-End Credit Risk Classification Pipeline

**Course:** Data Science (Fall 2026)  
**Department:** Department of Computer Science, National University of Computer & Emerging Sciences (FAST-NUCES)  
**Instructors:** Dr. Rabia Maqsood, Mrs. Faryal Saud  

---

## Work Distribution

> **Note:** Fill in your group members' full names and roll numbers below before final PDF submission.

| Project Component / Phase | Primary Responsibility | Supporting / Review |
| :--- | :--- | :--- |
| **Phase 1: Data Cleaning & Anti-Leakage Split** (`01_data_cleaning.ipynb`) | `[Member 1 Name & Roll No]` | `[Member 2 Name & Roll No]` |
| **Phase 2: EDA & Statistical Testing** (`02_eda_statistical_testing.ipynb`) | `[Member 2 Name & Roll No]` | `[Member 1 Name & Roll No]` |
| **Phase 3: Feature Engineering & Pipeline** (`03_feature_engineering.ipynb`, `src/features.py`) | `[Member 1 Name & Roll No]` | `[Member 2 Name & Roll No]` |
| **Phase 4: Binary Classification Modeling** (`04_modeling.ipynb`) | `[Member 2 Name & Roll No]` | `[Member 1 Name & Roll No]` |
| **Phase 5: Evaluation, Thresholds & Odds Ratios** (`05_evaluation_explainability.ipynb`) | `[Member 1 Name & Roll No]` | `[Member 2 Name & Roll No]` |
| **Phase 6: Dashboard, Documentation & Viva Prep** (`src/dashboard.py`, Report, Slides) | `[Member 1 & Member 2]` | Joint Review |

---

## Executive Summary

Financial institutions must evaluate loan applicants who often lack traditional credit bureau histories. Approving high-risk borrowers causes default losses, while rejecting reliable borrowers reduces credit access. Using the **Home Credit Default Risk** dataset (`307,511` training applications × `122` features; `8.07%` default rate), we built a **leak-free, end-to-end binary classification pipeline** and a **notebook-driven Streamlit dashboard** (`src/dashboard.py`).

- **Top Discriminative Model:** **Random Forest** (`150` trees, `max_depth=12`, `class_weight='balanced'`) achieved **0.7538 Test ROC-AUC** (`0.7500 ± 0.0062` 5-fold CV) and best calibration (**Log-Loss = `0.5585`**, **Brier Score = `0.1877`**).
- **Top Linear & Interpretable Model:** **L1 Lasso Logistic Regression** (`C=0.05`, `class_weight='balanced'`) achieved **0.7529 Test ROC-AUC** (`0.7498 ± 0.0062` 5-fold CV), highest **Test PR-AUC (`0.2321`)**, and automatically zeroed out `19 / 144` redundant predictors.

---

## Phase 1: Data Cleaning & Anti-Leakage Split

### 1.1 Data Acquisition & Integrity
- `application_train.csv`: `307,511 × 122` (`0` duplicates, `307,511` unique `SK_ID_CURR`)
- `application_test.csv`: `48,744 × 121` (`0` duplicates, `0` ID overlap with train)
- `TARGET` split: `282,686` repaid (`91.93%`) vs. `24,825` defaults (`8.07%`), an **11.39 : 1** imbalance.

### 1.2 Missing Value Taxonomy & Remediation (`67 / 122` columns with nulls)
- **Structural Nulls:** `OWN_CAR_AGE` is `NaN` for all `202,924` applicants with `FLAG_OWN_CAR == 'N'`.
- **MAR Nulls:** `41` columns have `>50%` missingness (`17` have `>60%`), predominantly building/housing attributes whose missingness varies systematically with `NAME_HOUSING_TYPE` (e.g., `66.40%` missing for `Rented apartment` vs. `36.14%` for `Municipal apartment`).
- **MCAR Nulls:** Isolated `<0.5%` nulls in `DAYS_LAST_PHONE_CHANGE` (`1`), `CNT_FAM_MEMBERS` (`2`), `AMT_ANNUITY` (`12`), `AMT_GOODS_PRICE` (`278`).
- **Remediation:** Dropped `28` redundant `_MODE`/`_MEDI` building columns and `10` quasi-constant columns (`>= 99.9%` single value, e.g., `FLAG_MOBIL` and 9 `FLAG_DOCUMENT_*` flags). Kept high-signal sparse features (`EXT_SOURCE_1` at `56.38%` missing) paired with **5 binary missingness indicator flags** (`EXT_SOURCE_1_MISSING`, `EXT_SOURCE_3_MISSING`, `OWN_CAR_AGE_MISSING`, `APARTMENTS_AVG_MISSING`, `AMT_REQ_CREDIT_BUREAU_YEAR_MISSING`).

### 1.3 Diagnosed Data Challenges & Fixes
- **`DAYS_EMPLOYED == 365243` Sentinel:** Flagged `55,374` train rows (`18.01%`) in `DAYS_EMPLOYED_ANOM` (`5.40%` default rate vs. `8.66%` when `ANOM=0`) and replaced `365243` with `NaN`.
- **Negative Day Offsets:** Converted `DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_REGISTRATION`, `DAYS_ID_PUBLISH`, and `DAYS_LAST_PHONE_CHANGE` into positive year/day scales (`AGE_YEARS` range `[20.5, 69.1]`).
- **Rare Categories:** Replaced `CODE_GENDER == 'XNA'` (`4` rows) and `NAME_FAMILY_STATUS == 'Unknown'` (`2` rows) with `NaN` for post-split mode imputation; retained `ORGANIZATION_TYPE == 'XNA'` (pensioners/unemployed).
- **Strict Anti-Leakage Split:** Stratified **70% Train (`215,257`) / 15% Val (`46,127`) / 15% Test (`46,127`)** split performed *before* fitting 99.9th-percentile Winsorization caps (`AMT_INCOME_TOTAL` capped at `900,000.00`), median/mode `SimpleImputer`s, and `log1p` transforms (`0` remaining `NaN`s).

---

## Phase 2: Exploratory Data Analysis & Statistical Testing

*(Performed strictly on `train_cleaned.csv`, `n = 215,257`.)*

### 2.1 Why Accuracy Is Invalid
Given majority class proportion $p_0 = 91.93\%$, a trivial classifier predicting $\hat{y} = 0$ for every applicant achieves **91.93% accuracy** ($\frac{0 + N_0}{N_0 + N_1}$) while achieving **0% Class-1 Recall** ($TP = 0$). Because False Negatives (default losses) outweigh False Positives, **ROC-AUC**, **PR-AUC**, and **Class-1 Precision/Recall/F1** are required.

![Target Class Imbalance](figures/02_target_imbalance.png)

### 2.2 Continuous & Categorical Risk Drivers
- **Mann-Whitney U Tests:** `EXT_SOURCE_2` (`0.4414` vs. `0.5734`, $p < 10^{-300}$), `EXT_SOURCE_3` ($p < 10^{-300}$), `AGE_YEARS` (`39.06` vs. `43.46` years, $p = 2.06 \times 10^{-296}$), and `YEARS_EMPLOYED` (`3.97` vs. `4.51` years, $p = 1.15 \times 10^{-270}$) strongly separate defaulters. Raw `AMT_ANNUITY` alone was not significant ($p = 0.532$), motivating ratio features.
- **Chi-Square Tests:** `OCCUPATION_TYPE` ($\chi^2 = 837.42$), `NAME_INCOME_TYPE` ($\chi^2 = 820.32$), `NAME_EDUCATION_TYPE` ($\chi^2 = 694.08$), `CODE_GENDER` ($\chi^2 = 646.33$), and `DAYS_EMPLOYED_ANOM` ($\chi^2 = 452.62$) all show $p \ll 0.001$.

![Continuous Risk Drivers](figures/02_continuous_kde.png)
![Categorical Default Rates](figures/02_categorical_default_rates.png)

### 2.3 Correlation & Multicollinearity Audit
- **Top Negative Correlations with `TARGET`:** `EXT_SOURCE_2` (`-0.1600`), `EXT_SOURCE_3` (`-0.1549`), `EXT_SOURCE_1` (`-0.0992`), `AGE_YEARS` (`-0.0792`).
- **Top Positive Correlations:** `REGION_RATING_CLIENT_W_CITY` (`+0.0610`), `REGION_RATING_CLIENT` (`+0.0584`), `REG_CITY_NOT_WORK_CITY` (`+0.0513`), plus all 5 missingness indicator flags.
- **Multicollinearity:** Identified `23` feature pairs with $|r| \ge 0.80$ (e.g., `DAYS_EMPLOYED_ANOM` vs. `FLAG_EMP_PHONE` `0.9998`, `OBS_60` vs. `OBS_30` `0.9983`, `AMT_GOODS_PRICE` vs. `AMT_CREDIT` `0.9868`).

![Correlation Heatmap](figures/02_correlation_heatmap.png)

---

## Phase 3: Feature Engineering, Encoding & Imbalance Handling

1. **9 Domain Features (`src/features.py`):** Engineered `EXT_SOURCE_MEAN` ($r = -0.2201$, stronger than any raw feature), `EXT_SOURCE_STD` ($r = +0.0761$), `CREDIT_TO_GOODS_RATIO` ($r = +0.0668$), `EMPLOYED_TO_AGE_RATIO` ($r = -0.0504$), `DEF_TO_OBS_30_RATIO` ($+0.0328$), `PAYMENT_TERM_MONTHS` ($-0.0327$), `INCOME_PER_FAMILY_MEMBER` ($-0.0156$), `ANNUITY_TO_INCOME_RATIO` ($+0.0148$, $p = 8.06 \times 10^{-18}$), and `CREDIT_TO_INCOME_RATIO`.
2. **`ColumnTransformer` Pipeline (`144` output features, `0` NaNs):**
   - `85` numeric features → `StandardScaler()`
   - `14` low-cardinality categoricals → `OneHotEncoder(handle_unknown='ignore', drop='if_binary')`
   - `2` high-cardinality categoricals (`OCCUPATION_TYPE`, `ORGANIZATION_TYPE`) → in-fold `TargetEncoder(cv=5, smooth='auto')`
3. **Imbalance Strategy:** Preserved true distributions in Val/Test; used cost-sensitive `class_weight='balanced'` (`0.5439` for class `0`, `6.1937` for class `1`) + Validation threshold tuning.

![Engineered Feature Correlations](figures/03_engineered_features_corr.png)

---

## Phase 4: Binary Classification Modeling

### 4.1 Diagnostic Experiment — Why OLS Linear Regression Fails
- **Out-of-range predictions:** `5,506` (`11.94%`) of Validation predictions fell below `0` (min `-0.1677`, max `0.4091`).
- **Heteroscedastic residuals:** Two parallel diagonal bands in residuals vs. fitted values.
- **Outlier sensitivity:** A `50×` `AMT_INCOME_TOTAL` perturbation shifted OLS unboundedly (`0.0854 → 0.2573`), whereas Logistic Regression stays bounded in `(0, 1)`.

![OLS Diagnostic](figures/04_ols_diagnostic.png)

### 4.2 Logistic Regression Suite & Tree Ensembles
- **L2 Ridge (`C` tuned):** Coefficient norm $\|\beta\|_2$ shrank from `1.1246` (`C=10.0`) to `0.8111` (`C=0.001`).
- **L1 Lasso (`C=0.05`):** Zeroed out `19 / 144` redundant features (`13.19%` sparsity), including collinear `FLAG_EMP_PHONE` and `OBS_60_CNT_SOCIAL_CIRCLE`.
- **Tree Ensembles:** Depth-constrained Decision Tree (`max_depth=6`) and Random Forest (`150` trees, `max_depth=12`).

![Ridge Shrinkage](figures/04_ridge_shrinkage.png)
![Random Forest Importance](figures/04_rf_feature_importance.png)

---

## Phase 5: Model Evaluation, Threshold Optimization & Explainability

### 5.1 Mandatory Model Comparison Table (Held-Out Test Set, `n = 46,127`)

| Model Name | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | P / R / F1 @ 0.50 | Tuned $t^*$ | P / R / F1 @ $t^*$ | Log-Loss | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (150 trees, max_depth=12, balanced)** | `0.7500 ± 0.0062` | **`0.7538`** | `0.2312` | `0.173 / 0.644 / 0.273` | `0.62` | `0.239 / 0.397 / 0.298` | **`0.5585`** | **`0.1877`** |
| **L1 Lasso Logistic Regression (C=0.05, balanced)** | `0.7498 ± 0.0062` | **`0.7529`** | **`0.2321`** | `0.164 / 0.691 / 0.265` | `0.68` | `0.241 / 0.385 / 0.297` | `0.5895` | `0.2018` |
| **Vanilla Logistic Regression (C=1e4, balanced)** | `0.7491 ± 0.0062` | `0.7523` | `0.2315` | `0.162 / 0.685 / 0.262` | `0.66` | `0.231 / 0.422 / 0.298` | `0.5899` | `0.2020` |
| **L2 Ridge Logistic Regression (C=10.0, balanced)** | `0.7491 ± 0.0062` | `0.7523` | `0.2315` | `0.162 / 0.685 / 0.262` | `0.66` | `0.231 / 0.422 / 0.298` | `0.5899` | `0.2020` |
| **Decision Tree (max_depth=6, balanced)** | `0.7231 ± 0.0045` | `0.7299` | `0.2034` | `0.163 / 0.615 / 0.258` | `0.66` | `0.216 / 0.383 / 0.276` | `0.6039` | `0.2087` |

![Combined ROC and PR Curves](figures/05_combined_roc_pr_curves.png)
![Confusion Matrix Comparison](figures/05_confusion_matrix_comparison.png)

### 5.2 Odds Ratios (`L1 Lasso, C=0.05`) & Error Analysis
- **Risk-Increasing ($\text{OR} > 1$):** `ORGANIZATION_TYPE` ($\text{OR}=1.522$, $+52.2\%$), `CODE_GENDER_M` ($\text{OR}=1.415$, $+41.5\%$), `CREDIT_TO_GOODS_RATIO` ($\text{OR}=1.204$, $+20.4\%$), `NAME_EDUCATION_TYPE_Lower secondary` ($\text{OR}=1.177$, $+17.6\%$), `EXT_SOURCE_1_MISSING` ($\text{OR}=1.131$, $+13.1\%$).
- **Risk-Reducing ($\text{OR} < 1$):** `EXT_SOURCE_MEAN` ($\text{OR}=0.687$, $-31.3\%$), `EXT_SOURCE_3` ($\text{OR}=0.762$, $-23.8\%$), `NAME_EDUCATION_TYPE_Higher education` ($\text{OR}=0.791$, $-20.9\%$), `NAME_FAMILY_STATUS_Married` ($\text{OR}=0.857$, $-14.3\%$).
- **Error Analysis:** Missed defaults (`FN`, `n = 2,246`) closely resemble non-defaults on surface metrics (`EXT_SOURCE_MEAN` median `0.493`, `AGE_YEARS` `42.7`) and exhibit the highest `EXT_SOURCE_1_MISSING` rate (`59.8%`).

![L1 Lasso Odds Ratios](figures/05_odds_ratios.png)

---

## Phase 6: Notebook-Driven Dashboard & Reproducibility

- Implemented `src/notebook_parser.py` and `src/dashboard.py` (Streamlit) accepting any `.ipynb` upload or workspace notebook, dynamically rendering KPIs, section outlines, chart galleries, HTML tables, and cell-by-cell walkthroughs.
- All raw and cleaned CSVs remain excluded via `.gitignore`; cleaned datasets (`train_cleaned.csv`, `val_cleaned.csv`, `test_cleaned.csv`, `application_test_cleaned.csv`, and `*_fe.csv`) are ready for GCR upload alongside this report.
