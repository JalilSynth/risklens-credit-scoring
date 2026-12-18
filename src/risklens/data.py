"""Feature table loading and the train/test split."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ID, TARGET = "sk_id_curr", "target"

NUMERIC = [
    "credit_to_income", "annuity_to_income", "credit_to_goods", "credit_to_annuity", "total_debt_to_income",
    "bureau_utilization", "amt_income_total", "amt_credit", "amt_annuity",
    "age_years", "employed_share_of_life", "employment_years", "id_age_years", "registration_years", "phone_age_years",
    "bur_history_years", "bur_years_since_last_loan", "bur_active_years_to_end",
    "bb_worst_dpd_bucket_12m", "bb_share_months_late_12m", "bb_worst_dpd_bucket_ever",
    "bur_max_days_overdue_now", "bur_overdue_amount", "bur_active_overdue_ratio",
    "inst_share_late", "inst_mean_days_late", "inst_max_days_late_12m", "inst_paid_ratio",
    "inst_dpd_last20", "inst_days_early_last20", "inst_underpay_last20",
    "bur_n_loans", "bur_n_active", "prev_n_apps", "prev_refusal_rate", "prev_n_approved",
    "prev_years_since_refusal", "prev_years_since_last_app", "prev_repay_ratio", "prev_app_to_credit",
    "ext_source_1", "ext_source_2", "ext_source_3", "ext_mean", "ext_min", "ext_23_prod",
    "region_rating_client", "region_rating_client_w_city", "def_30_cnt_social_circle",
    "amt_req_credit_bureau_year", "own_car_age", "cnt_children",
]
CATEGORICAL = [
    "contract_type", "name_income_type", "name_education_type", "name_family_status",
    "name_housing_type", "occupation_type", "flag_own_car", "flag_own_realty",
]
# Never used as model inputs: protected or proxy attributes.
EXCLUDED = ["code_gender"]

FAMILY = {  # used by the docs and the assistant
    "delinquency": ["bb_worst_dpd_bucket_12m", "bb_share_months_late_12m", "bb_worst_dpd_bucket_ever",
                    "bur_max_days_overdue_now", "bur_overdue_amount", "inst_share_late",
                    "inst_mean_days_late", "inst_max_days_late_12m", "inst_paid_ratio", "prev_refusal_rate"],
    "debt": ["credit_to_income", "annuity_to_income", "credit_to_goods", "total_debt_to_income",
             "bureau_utilization", "amt_income_total", "amt_credit", "amt_annuity"],
    "tenure": ["age_years", "employment_years", "id_age_years", "registration_years", "phone_age_years",
               "bur_history_years", "bur_years_since_last_loan"],
}


def load_features(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    # beeline csv2 prefixes columns with the table name
    df.columns = [c.split(".")[-1] for c in df.columns]
    for c in NUMERIC + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORICAL:
        df[c] = df[c].astype("string").replace({"": pd.NA, "NULL": pd.NA})
    return df


def split(df: pd.DataFrame, test_share: float = 0.3, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified random split. Home Credit has no application date, so an
    out-of-time split is not possible; the README says so."""
    rng = np.random.default_rng(seed)
    test_mask = np.zeros(len(df), dtype=bool)
    for t in (0, 1):
        idx = np.flatnonzero(df[TARGET].to_numpy() == t)
        k = int(round(test_share * len(idx)))
        test_mask[rng.choice(idx, k, replace=False)] = True
    return df[~test_mask].reset_index(drop=True), df[test_mask].reset_index(drop=True)
