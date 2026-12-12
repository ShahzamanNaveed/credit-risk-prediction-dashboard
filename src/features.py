"""Reusable domain feature engineering and preprocessing utilities."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder


ENGINEERED_FEATURES = [
    'CREDIT_TO_INCOME_RATIO',
    'ANNUITY_TO_INCOME_RATIO',
    'CREDIT_TO_GOODS_RATIO',
    'PAYMENT_TERM_MONTHS',
    'INCOME_PER_FAMILY_MEMBER',
    'EMPLOYED_TO_AGE_RATIO',
    'EXT_SOURCE_MEAN',
    'EXT_SOURCE_STD',
    'DEF_TO_OBS_30_RATIO',
]


def engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-wise domain financial ratios and cross-bureau aggregations."""
    out = df.copy()

    safe_income = out['AMT_INCOME_TOTAL'].clip(lower=1.0)
    safe_goods = out['AMT_GOODS_PRICE'].clip(lower=1.0)
    safe_annuity = out['AMT_ANNUITY'].clip(lower=1.0)
    safe_fam = out['CNT_FAM_MEMBERS'].clip(lower=1.0)
    safe_age = out['AGE_YEARS'].clip(lower=1.0)

    out['CREDIT_TO_INCOME_RATIO'] = out['AMT_CREDIT'] / safe_income
    out['ANNUITY_TO_INCOME_RATIO'] = out['AMT_ANNUITY'] / safe_income
    out['CREDIT_TO_GOODS_RATIO'] = out['AMT_CREDIT'] / safe_goods
    out['PAYMENT_TERM_MONTHS'] = out['AMT_CREDIT'] / safe_annuity
    out['INCOME_PER_FAMILY_MEMBER'] = out['AMT_INCOME_TOTAL'] / safe_fam
    out['EMPLOYED_TO_AGE_RATIO'] = out['YEARS_EMPLOYED'] / safe_age

    ext_cols = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
    out['EXT_SOURCE_MEAN'] = out[ext_cols].mean(axis=1)
    out['EXT_SOURCE_STD'] = out[ext_cols].std(axis=1)

    out['DEF_TO_OBS_30_RATIO'] = out['DEF_30_CNT_SOCIAL_CIRCLE'] / (
        out['OBS_30_CNT_SOCIAL_CIRCLE'].clip(lower=0.0) + 1.0
    )

    return out


def split_feature_types(df: pd.DataFrame, high_card_threshold: int = 10):
    """Partition feature columns into numeric, low-cardinality, and high-cardinality lists."""
    ignore_cols = {'SK_ID_CURR', 'TARGET'}
    feature_cols = [c for c in df.columns if c not in ignore_cols]

    cat_cols = df[feature_cols].select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    low_card_cols = [c for c in cat_cols if df[c].nunique() <= high_card_threshold]
    high_card_cols = [c for c in cat_cols if df[c].nunique() > high_card_threshold]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    return num_cols, low_card_cols, high_card_cols


def build_preprocessor(X_sample: pd.DataFrame, high_card_threshold: int = 10) -> ColumnTransformer:
    """Build an unfitted leak-free ColumnTransformer (OHE + in-fold TargetEncoder + RobustScaler)."""
    num_cols, low_card_cols, high_card_cols = split_feature_types(
        X_sample, high_card_threshold=high_card_threshold
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            (
                'low_card_ohe',
                OneHotEncoder(handle_unknown='ignore', drop='if_binary', sparse_output=False),
                low_card_cols,
            ),
            (
                'high_card_target',
                TargetEncoder(
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                    smooth='auto',
                    target_type='binary',
                ),
                high_card_cols,
            ),
        ],
        remainder='drop',
        verbose_feature_names_out=False,
    )
    return preprocessor
