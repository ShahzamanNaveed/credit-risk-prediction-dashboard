# Home Credit Default Risk: Credit Risk Classification Pipeline

**Course:** Data Science (Fall 2026)  
**Department:** Department of Computer Science, FAST-NUCES  
**Instructors:** Dr. Rabia Maqsood, Mrs. Faryal Saud  

---

## Introduction & Problem Overview

Lending institutions regularly receive loan applications from individuals who lack formal credit bureau histories. Approving an applicant who later defaults directly hurts the lender through lost principal, while rejecting a reliable borrower denies credit to someone who would have repaid on time. The goal of this project is to build a leak-free, end-to-end binary classification pipeline on the **Home Credit Default Risk** dataset to estimate whether a loan applicant will experience payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`).

All analysis, cleaning, feature engineering, modeling, and evaluation were carried out sequentially across five Jupyter notebooks (`notebooks/01` through `notebooks/05`), supported by reusable preprocessing code in `src/features.py` and an interactive Streamlit dashboard (`src/dashboard.py`) that accepts any `.ipynb` file and renders its results dynamically.

---

## 1. Data Cleaning & Anti-Leakage Preparation

Before any modeling or visualization, we audited `application_train.csv` and `application_test.csv` in `01_data_cleaning.ipynb` to verify their structure and uncover hidden data quality issues.

### 1.1 Dataset Verification
The training table (`application_train.csv`) contains **307,511 rows and 122 columns**, and the unlabelled inference table (`application_test.csv`) contains **48,744 rows and 121 columns**. Both files had zero duplicate rows, unique `SK_ID_CURR` identifiers, and zero ID overlap between train and test. In the training set, **282,686** applicants repaid on time (`91.93%`) while **24,825** had payment difficulties (`8.07%`), giving an **11.39 : 1** class imbalance.

### 1.2 Understanding and Handling Missing Values
A column-by-column scan showed that **67 of the 122 columns** had missing values—41 of them missing more than half their entries, and 17 missing more than 60%. Rather than dropping everything above a fixed percentage, we grouped missingness into three distinct mechanisms:

- **Structural Nulls (Not Applicable):** `OWN_CAR_AGE` is missing for all **202,924** applicants who do not own a car (`FLAG_OWN_CAR == 'N'`), and for only 5 applicants who do own one.
- **Missing at Random (MAR):** Apartment and building characteristics (`COMMONAREA_*`, `LIVINGAPARTMENTS_*`, `FLOORSMIN_*`, `YEARS_BUILD_*`) are 50%–70% missing, and their missingness depends directly on `NAME_HOUSING_TYPE` (for example, `APARTMENTS_AVG` is missing in `66.40%` of *Rented apartment* applications versus `36.14%` of *Municipal apartment* applications).
- **Missing Completely at Random (MCAR):** Tiny, isolated gaps (`< 0.5%`) appear in `DAYS_LAST_PHONE_CHANGE` (1 row), `CNT_FAM_MEMBERS` (2 rows), `AMT_ANNUITY` (12 rows), and `AMT_GOODS_PRICE` (278 rows).

Because external credit scores like `EXT_SOURCE_1` (`56.38%` missing in train) are among the strongest predictors of default, dropping all sparse columns would have thrown away valuable signal. Instead, we removed **28 redundant `_MODE` and `_MEDI` building columns** (keeping `_AVG` and `TOTALAREA_MODE`) along with **10 quasi-constant columns** where a single value appeared in at least `99.9%` of rows (`FLAG_MOBIL` and 9 rare `FLAG_DOCUMENT_*` flags). Before imputing, we also created **5 binary missingness indicator flags** (`EXT_SOURCE_1_MISSING`, `EXT_SOURCE_3_MISSING`, `OWN_CAR_AGE_MISSING`, `APARTMENTS_AVG_MISSING`, and `AMT_REQ_CREDIT_BUREAU_YEAR_MISSING`) so models can learn from whether a record was absent.

### 1.3 Fixing Anomalies, Scales, and Outliers
Our data audit also surfaced several anomalies that needed careful handling:
- **`DAYS_EMPLOYED == 365243` Sentinel:** Exactly **55,374** training rows (`18.01%`) and **9,274** test rows (`19.03%`) contained `365243` (~1,000 years) as a placeholder for pensioners and unemployed applicants. Those rows had a **5.40%** default rate compared to **8.66%** for everyone else. We preserved that signal in a new `DAYS_EMPLOYED_ANOM` flag and replaced `365243` with `NaN`.
- **Negative Day Counts:** Columns such as `DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_REGISTRATION`, `DAYS_ID_PUBLISH`, and `DAYS_LAST_PHONE_CHANGE` were stored as negative offsets relative to the application date. We converted all of them to positive scales (such as `AGE_YEARS`, ranging from `20.5` to `69.1` years).
- **Rare Categories:** `CODE_GENDER` had 4 `'XNA'` entries and `NAME_FAMILY_STATUS` had 2 `'Unknown'` entries in the training set; both were set to `NaN` for post-split mode imputation. In contrast, `'XNA'` in `ORGANIZATION_TYPE` represents pensioners and unemployed applicants and was kept as a valid category.

### 1.4 Anti-Leakage Split and Clean Export
To prevent any test or validation information from leaking into preprocessing, we performed a **stratified 70% / 15% / 15% split** before fitting any imputers or outlier caps. This produced **215,257** training rows (`8.0727%` default rate), **46,127** validation rows (`8.0734%`), and **46,127** held-out test rows (`8.0734%`).

Using **only the training split**, we computed 99.9th-percentile Winsorization upper caps (for instance, capping `AMT_INCOME_TOTAL` from a `117,000,000` outlier down to `900,000.00`, `OBS_30_CNT_SOCIAL_CIRCLE` from `348` to `17.00`, and `OWN_CAR_AGE` from `91` to `65.00`), fit median and mode `SimpleImputer`s, and added `log1p` transforms (`LOG_AMT_INCOME_TOTAL`, `LOG_AMT_CREDIT`, `LOG_AMT_ANNUITY`, `LOG_AMT_GOODS_PRICE`). All cleaned splits were verified to have **0 remaining `NaN`s** and exported to `data/cleaned/`.

---

## 2. Exploratory Data Analysis & Statistical Testing

All exploratory analysis in `02_eda_statistical_testing.ipynb` was restricted to `train_cleaned.csv` (`n = 215,257`).

### 2.1 Why Accuracy Fails on This Dataset
Accuracy measures overall correct predictions: `(TP + TN) / (TP + TN + FP + FN)`. Because `91.93%` of training applicants belong to `TARGET = 0`, a naive model that predicts `0` for every single applicant achieves **91.93% accuracy** while catching **0% of actual defaulters** (`Class-1 Recall = 0%`). In credit risk, missing a defaulter is far costlier than flagging a good borrower for review, so we evaluate models using **ROC-AUC**, **Precision-Recall AUC (PR-AUC)**, **Class-1 Precision / Recall / F1**, **Log-Loss**, and **Brier Score**.

![Target Class Imbalance](figures/02_target_imbalance.png)

### 2.2 Continuous and Categorical Risk Drivers
To verify which differences between defaulters and non-defaulters were statistically meaningful, we paired visual profiling with hypothesis tests:

- **Continuous Features (Mann-Whitney U Tests):** External credit scores showed the clearest separation, with median `EXT_SOURCE_2` dropping from `0.5734` for non-defaulters to `0.4414` for defaulters (*p* < 10⁻³⁰⁰), alongside strong separation in `EXT_SOURCE_3` (*p* < 10⁻³⁰⁰). Defaulters were also younger (`AGE_YEARS` median `39.06` vs. `43.46` years, *p* = 2.06 × 10⁻²⁹⁶) and had shorter employment tenure (`YEARS_EMPLOYED` median `3.97` vs. `4.51` years, *p* = 1.15 × 10⁻²⁷⁰). Interestingly, raw `AMT_ANNUITY` alone was not statistically significant (*p* = 0.532), showing that loan payment size only matters when compared against income.
- **Categorical Features (Chi-Square Tests):** Default rates varied strongly across categories (*p* << 0.001 for all tested attributes), led by `OCCUPATION_TYPE` (χ² = 837.42), `NAME_INCOME_TYPE` (χ² = 820.32), `NAME_EDUCATION_TYPE` (χ² = 694.08), `CODE_GENDER` (χ² = 646.33), and `DAYS_EMPLOYED_ANOM` (χ² = 452.62). Applicants with secondary/lower-secondary education, male applicants, cash loans, and manual labor occupations consistently defaulted above the `8.07%` average.

![Continuous Risk Drivers](figures/02_continuous_kde.png)
![Categorical Default Rates](figures/02_categorical_default_rates.png)

### 2.3 Correlation and Multicollinearity Audit
Pearson correlation analysis confirmed that `EXT_SOURCE_2` (`-0.1600`), `EXT_SOURCE_3` (`-0.1549`), `EXT_SOURCE_1` (`-0.0992`), `AGE_YEARS` (`-0.0792`), and `YEARS_EMPLOYED` (`-0.0642`) are the strongest negative correlates with default, while `REGION_RATING_CLIENT_W_CITY` (`+0.0610`), `REGION_RATING_CLIENT` (`+0.0584`), `REG_CITY_NOT_WORK_CITY` (`+0.0513`), and **all 5 missingness indicator flags** (`+0.0197` to `+0.0388`) are positively correlated with default.

At the same time, a full pairwise scan revealed **23 feature pairs with |r| ≥ 0.80**—notably `DAYS_EMPLOYED_ANOM` vs. `FLAG_EMP_PHONE` (`0.9998`), `OBS_60_CNT_SOCIAL_CIRCLE` vs. `OBS_30_CNT_SOCIAL_CIRCLE` (`0.9983`), `AMT_GOODS_PRICE` vs. `AMT_CREDIT` (`0.9868`), and `REGION_RATING_CLIENT_W_CITY` vs. `REGION_RATING_CLIENT` (`0.9506`). This collinearity directly motivated creating financial ratios in Phase 3 and applying Ridge/Lasso regularization in Phase 4.

![Correlation Heatmap](figures/02_correlation_heatmap.png)

---

## 3. Feature Engineering, Encoding & Class Imbalance

In `03_feature_engineering.ipynb` and `src/features.py`, we engineered **9 row-wise domain features** (zero leakage, `0` NaNs, `0` Infs) and verified their predictive value on the training split:

- **`EXT_SOURCE_MEAN` (`r = -0.2201`, *p* < 10⁻³⁰⁰):** Combining all three external credit scores produced a stronger predictor than any single raw feature in the dataset, while **`EXT_SOURCE_STD` (`r = +0.0761`, *p* = 3.98 × 10⁻²⁶²)** captured disagreement across bureaus.
- **`CREDIT_TO_GOODS_RATIO` (`r = +0.0668`, *p* = 1.29 × 10⁻²⁰⁰):** Showed that financing more than the underlying goods price elevates default risk.
- **`ANNUITY_TO_INCOME_RATIO` (`r = +0.0148`, *p* = 8.06 × 10⁻¹⁸):** Extracted significant repayment-burden signal from `AMT_ANNUITY`, which had been non-significant on its own.
- **Additional ratios:** `EMPLOYED_TO_AGE_RATIO` (`-0.0504`), `DEF_TO_OBS_30_RATIO` (`+0.0328`), `PAYMENT_TERM_MONTHS` (`-0.0327`), `INCOME_PER_FAMILY_MEMBER` (`-0.0156`), and `CREDIT_TO_INCOME_RATIO` (`-0.0076`).

![Engineered Feature Correlations](figures/03_engineered_features_corr.png)

All preprocessing was packaged into `build_preprocessor()` using a `scikit-learn` `ColumnTransformer` producing **144 features** (`0` NaNs): `StandardScaler()` for 85 numeric features, `OneHotEncoder(handle_unknown='ignore', drop='if_binary')` for 14 low-cardinality categoricals, and out-of-fold `TargetEncoder(cv=StratifiedKFold(5), smooth='auto')` for high-cardinality `OCCUPATION_TYPE` and `ORGANIZATION_TYPE`. To handle class imbalance without synthetic data leakage, we kept Validation and Test at their true distributions and used cost-sensitive `class_weight='balanced'` (`0.5439` for class `0`, `6.1937` for class `1`).

---

## 4. Binary Classification Modeling

### 4.1 Why Linear Regression Fails (OLS Diagnostic)
In `04_modeling.ipynb`, fitting an Ordinary Least Squares (`LinearRegression`) model on `TARGET` and predicting on the validation set (`n = 46,127`) empirically demonstrated why linear regression is unsuitable for binary classification:
1. **Out-of-range predictions:** `5,506` predictions (`11.94%`) fell below `0` (ranging from `-0.1677` to `0.4091`), which cannot be interpreted as probabilities.
2. **Heteroscedastic residuals:** Plotting residuals against fitted values produced two parallel diagonal bands with non-constant error variance.
3. **Outlier sensitivity:** Perturbing `AMT_INCOME_TOTAL` by `50×` on a test applicant pushed OLS linearly from `0.0854` to `0.2573`, whereas Logistic Regression remains bounded in `(0, 1)`.

![OLS Diagnostic](figures/04_ols_diagnostic.png)

### 4.2 Logistic Regression Suite & Tree Ensembles
Every classifier was wrapped inside a leak-free `Pipeline` and evaluated with **5-fold Stratified CV** on `X_train`:
- **Vanilla Logistic Regression (`C=1e4`):** Weak-penalty baseline (`0.75040` Val ROC-AUC; `0.7491 ± 0.0062` CV).
- **L2 Ridge Logistic Regression:** Tuning `C` across `[0.001, 0.01, 0.1, 1.0, 10.0]` showed smooth coefficient shrinkage (`||β||₂` falling from `1.1246` to `0.8111`), achieving `0.75042` Val ROC-AUC at `C=10.0`.
- **L1 Lasso Logistic Regression:** Tuning `C` selected `C=0.05` (`0.75092` Val ROC-AUC; `0.7498 ± 0.0062` CV) while zeroing out **19 of 144** redundant predictors (`13.19%` sparsity), including collinear `FLAG_EMP_PHONE` and `OBS_60_CNT_SOCIAL_CIRCLE`.
- **Decision Tree (`max_depth=6, min_samples_leaf=50`):** Depth-constrained interpretable baseline (`0.72577` Val ROC-AUC; `0.7231 ± 0.0045` CV).
- **Random Forest (`150 trees, max_depth=12, min_samples_leaf=30`):** Bagging ensemble benchmark (`0.75206` Val ROC-AUC; **`0.7500 ± 0.0062` CV**).

![Ridge Shrinkage](figures/04_ridge_shrinkage.png)
![Random Forest Importance](figures/04_rf_feature_importance.png)

---

## 5. Model Evaluation, Threshold Optimization & Explainability

### 5.1 Threshold Tuning & Held-Out Test Leaderboard
Because `class_weight='balanced'` shifts predicted probabilities upward, using a `0.50` cutoff produces too many false alarms. In `05_evaluation_explainability.ipynb`, we swept thresholds `t ∈ [0.10, 0.90]` **strictly on the validation set** to maximize Class-1 F1-score, then evaluated all five models on the held-out test set (`n = 46,127`):

| Model Name | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | P / R / F1 @ 0.50 | Tuned t* | P / R / F1 @ t* | Log-Loss | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (150 trees, max_depth=12, balanced)** | `0.7500 ± 0.0062` | **0.7538** | `0.2312` | `0.173 / 0.644 / 0.273` | `0.62` | `0.239 / 0.397 / 0.298` | **0.5585** | **0.1877** |
| **L1 Lasso Logistic Regression (C=0.05, balanced)** | `0.7498 ± 0.0062` | **0.7529** | **0.2321** | `0.164 / 0.691 / 0.265` | `0.68` | `0.241 / 0.385 / 0.297` | `0.5895` | `0.2018` |
| **Vanilla Logistic Regression (C=1e4, balanced)** | `0.7491 ± 0.0062` | `0.7523` | `0.2315` | `0.162 / 0.685 / 0.262` | `0.66` | `0.231 / 0.422 / 0.298` | `0.5899` | `0.2020` |
| **L2 Ridge Logistic Regression (C=10.0, balanced)** | `0.7491 ± 0.0062` | `0.7523` | `0.2315` | `0.162 / 0.685 / 0.262` | `0.66` | `0.231 / 0.422 / 0.298` | `0.5899` | `0.2020` |
| **Decision Tree (max_depth=6, balanced)** | `0.7231 ± 0.0045` | `0.7299` | `0.2034` | `0.163 / 0.615 / 0.258` | `0.66` | `0.216 / 0.383 / 0.276` | `0.6039` | `0.2087` |

Overall, **Random Forest** achieved the strongest Test ROC-AUC (`0.7538`) and best probability calibration (Log-Loss `0.5585`, Brier `0.1877`), while **L1 Lasso** led on Test PR-AUC (`0.2321`) and matched Random Forest's tuned F1-score (`0.297` vs. `0.298`) with full linear interpretability.

![Combined ROC and PR Curves](figures/05_combined_roc_pr_curves.png)
![Confusion Matrix Comparison](figures/05_confusion_matrix_comparison.png)

### 5.2 Odds Ratios & Error Analysis
Converting the L1 Lasso coefficients into Odds Ratios (`OR = exp(β)`) highlights clear, actionable credit-risk drivers:
- **Risk-Increasing Factors (`OR > 1`):** `ORGANIZATION_TYPE` (`OR = 1.522`, `+52.2%` odds), `CODE_GENDER_M` (`OR = 1.415`, `+41.5%`), `CREDIT_TO_GOODS_RATIO` (`OR = 1.204`, `+20.4%`), `NAME_EDUCATION_TYPE_Lower secondary` (`OR = 1.177`, `+17.6%`), and `EXT_SOURCE_1_MISSING` (`OR = 1.131`, `+13.1%`).
- **Risk-Reducing Factors (`OR < 1`):** `EXT_SOURCE_MEAN` (`OR = 0.687`, `-31.3%` default odds per `+1` SD), `EXT_SOURCE_3` (`OR = 0.762`, `-23.8%`), `NAME_EDUCATION_TYPE_Higher education` (`OR = 0.791`, `-20.9%`), and `NAME_FAMILY_STATUS_Married` (`OR = 0.857`, `-14.3%`).

Inspecting errors from **Random Forest @ `t* = 0.62`** on the test set showed that missed defaults (`FN`, `n = 2,246`) look very similar to non-defaulters on surface application fields (`EXT_SOURCE_MEAN` median `0.493` vs. `0.543`, `AGE_YEARS` `42.7` vs. `44.8`) and have the highest rate of missing `EXT_SOURCE_1` (`59.8%`). Incorporating auxiliary repayment-history tables (`bureau.csv`, `installments_payments.csv`) would be the natural next step to catch those hidden-risk borrowers.

![L1 Lasso Odds Ratios](figures/05_odds_ratios.png)

---

## 6. Notebook-Driven Dashboard & Deliverables

To meet the interactive dashboard requirement, `src/notebook_parser.py` and `src/dashboard.py` implement a Streamlit application (`streamlit run src/dashboard.py`) that accepts any uploaded `.ipynb` file or workspace notebook and dynamically renders its overview, section outline, visual chart gallery, styled tables, and cell-by-cell walkthrough. Cleaned datasets (`data/cleaned/*.csv`), reproducible notebooks (`notebooks/*.ipynb`), and this consolidated PDF report (`reports/DS_Final_Project_Report.pdf`) are packaged for submission alongside the GitHub repository.
