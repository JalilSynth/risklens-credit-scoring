"""Plain-English description of every model feature (used by docs and the assistant)."""

FEATURES = {
    "credit_to_income": ("Loan amount divided by annual income", "debt", "ratio"),
    "annuity_to_income": ("Yearly loan payment divided by annual income", "debt", "ratio"),
    "credit_to_goods": ("Loan amount divided by the price of the goods financed", "debt", "ratio"),
    "total_debt_to_income": ("Active bureau debt plus this loan, divided by annual income", "debt", "ratio"),
    "bureau_utilization": ("Active bureau debt divided by active bureau credit limit", "debt", "ratio"),
    "amt_income_total": ("Declared annual income", "debt", "amount"),
    "amt_credit": ("Requested loan amount", "debt", "amount"),
    "amt_annuity": ("Yearly loan payment", "debt", "amount"),
    "age_years": ("Applicant age in years", "tenure", "years"),
    "employment_years": ("Years in current employment (missing if not employed)", "tenure", "years"),
    "id_age_years": ("Years since the ID document was issued", "tenure", "years"),
    "registration_years": ("Years since the applicant changed registration", "tenure", "years"),
    "phone_age_years": ("Years since the applicant last changed phone", "tenure", "years"),
    "bur_history_years": ("Length of credit history in the bureau, years", "tenure", "years"),
    "bur_years_since_last_loan": ("Years since the most recent bureau loan was opened", "tenure", "years"),
    "bb_worst_dpd_bucket_12m": ("Worst bureau delinquency bucket in the last 12 months (0 none, 1 = 1-30 days, 5 = 120+)", "delinquency", "bucket"),
    "bb_share_months_late_12m": ("Share of bureau months with a late payment, last 12 months", "delinquency", "share"),
    "bb_worst_dpd_bucket_ever": ("Worst bureau delinquency bucket ever", "delinquency", "bucket"),
    "bur_max_days_overdue_now": ("Days overdue today on any bureau loan", "delinquency", "days"),
    "bur_overdue_amount": ("Amount currently overdue in the bureau", "delinquency", "amount"),
    "inst_share_late": ("Share of past Home Credit installments paid late", "delinquency", "share"),
    "inst_mean_days_late": ("Average days late per past installment", "delinquency", "days"),
    "inst_max_days_late_12m": ("Most days late on an installment in the last year", "delinquency", "days"),
    "inst_paid_ratio": ("Total paid divided by total due on past installments", "delinquency", "ratio"),
    "bur_n_loans": ("Number of loans in the bureau", "activity", "count"),
    "bur_n_active": ("Number of active loans in the bureau", "activity", "count"),
    "prev_n_apps": ("Number of previous Home Credit applications", "activity", "count"),
    "prev_refusal_rate": ("Share of previous Home Credit applications that were refused", "delinquency", "share"),
    "prev_n_approved": ("Number of previous approved Home Credit applications", "activity", "count"),
    "ext_source_1": ("External credit score 1 (0 to 1, higher is safer)", "external", "score"),
    "ext_source_2": ("External credit score 2 (0 to 1, higher is safer)", "external", "score"),
    "ext_source_3": ("External credit score 3 (0 to 1, higher is safer)", "external", "score"),
    "region_rating_client": ("Home Credit rating of the applicant's region (1 best, 3 worst)", "profile", "rating"),
    "cnt_children": ("Number of children", "profile", "count"),
    "contract_type": ("Product: cash or revolving loan", "profile", "category"),
    "name_income_type": ("Income type (working, pensioner, ...)", "profile", "category"),
    "name_education_type": ("Highest education level", "profile", "category"),
    "name_family_status": ("Family status", "profile", "category"),
    "name_housing_type": ("Housing situation", "profile", "category"),
    "occupation_type": ("Occupation", "profile", "category"),
    "flag_own_car": ("Owns a car (Y/N)", "profile", "category"),
    "flag_own_realty": ("Owns real estate (Y/N)", "profile", "category"),
}


def describe(name: str) -> str:
    return FEATURES.get(name, (name, "", ""))[0]


def family(name: str) -> str:
    return FEATURES.get(name, ("", "other", ""))[1]
