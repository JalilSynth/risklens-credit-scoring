-- Feature layer: one row per applicant. Three families, as a credit risk team
-- would name them: delinquency, debt ratios and tenure (antiquity).
CREATE DATABASE IF NOT EXISTS features;

-- Delinquency in the bureau monthly history, last 12 months vs. whole history.
DROP TABLE IF EXISTS features.bureau_delinquency;
CREATE TABLE features.bureau_delinquency STORED AS ORC AS
SELECT b.sk_id_curr,
       MAX(CASE WHEN bb.years_back = 0 THEN bb.dpd_bucket END)                      AS bb_worst_dpd_bucket_12m,
       AVG(CASE WHEN bb.years_back = 0 THEN IF(bb.dpd_bucket > 0, 1, 0) END)         AS bb_share_months_late_12m,
       MAX(bb.dpd_bucket)                                                            AS bb_worst_dpd_bucket_ever,
       MAX(IF(bb.dpd_bucket >= 2, 1, 0))                                             AS bb_ever_30dpd,
       COUNT(*)                                                                      AS bb_n_months
FROM curated.bureau b
JOIN curated.bureau_balance bb ON b.sk_id_bureau = bb.sk_id_bureau
GROUP BY b.sk_id_curr;

-- Bureau loans: debt load, current overdue and length of credit history.
DROP TABLE IF EXISTS features.bureau_agg;
CREATE TABLE features.bureau_agg STORED AS ORC AS
SELECT sk_id_curr,
       COUNT(*)                                                          AS bur_n_loans,
       SUM(IF(credit_active = 'active', 1, 0))                           AS bur_n_active,
       SUM(IF(credit_active = 'active', COALESCE(amt_credit_sum_debt, 0), 0)) AS bur_active_debt,
       SUM(IF(credit_active = 'active', COALESCE(amt_credit_sum, 0), 0))      AS bur_active_credit,
       MAX(COALESCE(credit_day_overdue, 0))                              AS bur_max_days_overdue_now,
       SUM(COALESCE(amt_credit_sum_overdue, 0))                          AS bur_overdue_amount,
       SUM(IF(credit_active = 'bad_debt', 1, 0))                         AS bur_n_bad_debt,
       -MIN(days_credit) / 365.25                                        AS bur_history_years,
       -MAX(days_credit) / 365.25                                        AS bur_years_since_last_loan
FROM curated.bureau
GROUP BY sk_id_curr;

-- Previous Home Credit applications: refusals.
DROP TABLE IF EXISTS features.previous_agg;
CREATE TABLE features.previous_agg STORED AS ORC AS
SELECT sk_id_curr,
       COUNT(*)                                       AS prev_n_apps,
       AVG(IF(contract_status = 'refused', 1, 0))     AS prev_refusal_rate,
       SUM(IF(contract_status = 'approved', 1, 0))    AS prev_n_approved
FROM curated.previous_application
GROUP BY sk_id_curr;

-- Installment behaviour: late payments, overall and in the last year.
DROP TABLE IF EXISTS features.installments_agg;
CREATE TABLE features.installments_agg STORED AS ORC AS
SELECT sk_id_curr,
       COUNT(*)                                                                     AS inst_n,
       AVG(IF(days_entry_payment > days_instalment, 1, 0))                          AS inst_share_late,
       AVG(GREATEST(days_entry_payment - days_instalment, 0))                       AS inst_mean_days_late,
       MAX(CASE WHEN years_back = 0 THEN GREATEST(days_entry_payment - days_instalment, 0) END) AS inst_max_days_late_12m,
       SUM(amt_payment) / NULLIF(SUM(amt_instalment), 0)                            AS inst_paid_ratio
FROM curated.installments
WHERE days_entry_payment IS NOT NULL
GROUP BY sk_id_curr;

-- Final applicant table.
DROP TABLE IF EXISTS features.applicant_features;
CREATE TABLE features.applicant_features STORED AS ORC AS
SELECT a.sk_id_curr, a.target, a.contract_type,
       -- debt ratios
       a.amt_credit / NULLIF(a.amt_income_total, 0)                          AS credit_to_income,
       a.amt_annuity / NULLIF(a.amt_income_total, 0)                         AS annuity_to_income,
       a.amt_credit / NULLIF(a.amt_goods_price, 0)                           AS credit_to_goods,
       (COALESCE(bu.bur_active_debt, 0) + a.amt_credit) / NULLIF(a.amt_income_total, 0) AS total_debt_to_income,
       bu.bur_active_debt / NULLIF(bu.bur_active_credit, 0)                  AS bureau_utilization,
       a.amt_income_total, a.amt_credit, a.amt_annuity,
       -- tenure / antiquity
       -a.days_birth / 365.25                                                AS age_years,
       -a.days_employed / 365.25                                             AS employment_years,
       IF(a.days_employed IS NULL, 1, 0)                                     AS not_employed_flag,
       -a.days_id_publish / 365.25                                           AS id_age_years,
       -a.days_registration / 365.25                                         AS registration_years,
       -a.days_last_phone_change / 365.25                                    AS phone_age_years,
       bu.bur_history_years, bu.bur_years_since_last_loan,
       -- delinquency
       bd.bb_worst_dpd_bucket_12m, bd.bb_share_months_late_12m, bd.bb_worst_dpd_bucket_ever, bd.bb_ever_30dpd,
       bu.bur_max_days_overdue_now, bu.bur_overdue_amount, bu.bur_n_bad_debt,
       ia.inst_share_late, ia.inst_mean_days_late, ia.inst_max_days_late_12m, ia.inst_paid_ratio,
       -- activity
       COALESCE(bu.bur_n_loans, 0) AS bur_n_loans, COALESCE(bu.bur_n_active, 0) AS bur_n_active,
       COALESCE(pa.prev_n_apps, 0) AS prev_n_apps, pa.prev_refusal_rate, COALESCE(pa.prev_n_approved, 0) AS prev_n_approved,
       -- applicant profile
       a.ext_source_1, a.ext_source_2, a.ext_source_3,
       a.region_rating_client, a.cnt_children,
       a.name_income_type, a.name_education_type, a.name_family_status, a.name_housing_type,
       a.occupation_type, a.flag_own_car, a.flag_own_realty
FROM curated.applicant a
LEFT JOIN features.bureau_agg bu       ON a.sk_id_curr = bu.sk_id_curr
LEFT JOIN features.bureau_delinquency bd ON a.sk_id_curr = bd.sk_id_curr
LEFT JOIN features.previous_agg pa     ON a.sk_id_curr = pa.sk_id_curr
LEFT JOIN features.installments_agg ia ON a.sk_id_curr = ia.sk_id_curr;
