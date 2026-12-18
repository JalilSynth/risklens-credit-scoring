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
       SUM(IF(credit_active = 'active', COALESCE(amt_credit_sum_overdue, 0), 0))
         / NULLIF(SUM(IF(credit_active = 'active', COALESCE(amt_credit_sum_debt, 0), 0)), 0) AS bur_active_overdue_ratio,
       MAX(IF(credit_active = 'active', days_credit_enddate, NULL)) / 365.25 AS bur_active_years_to_end,
       -MIN(days_credit) / 365.25                                        AS bur_history_years,
       -MAX(days_credit) / 365.25                                        AS bur_years_since_last_loan
FROM curated.bureau
GROUP BY sk_id_curr;

-- Previous Home Credit applications: refusals, recency and implied price.
-- Only the last application per contract (Home Credit duplicates the others).
DROP TABLE IF EXISTS features.previous_agg;
CREATE TABLE features.previous_agg STORED AS ORC AS
SELECT sk_id_curr,
       COUNT(*)                                                         AS prev_n_apps,
       AVG(IF(contract_status = 'refused', 1, 0))                       AS prev_refusal_rate,
       SUM(IF(contract_status = 'approved', 1, 0))                      AS prev_n_approved,
       -MAX(IF(contract_status = 'refused', days_decision, NULL)) / 365.25 AS prev_years_since_refusal,
       -MAX(days_decision) / 365.25                                     AS prev_years_since_last_app,
       -- total repaid / amount lent on approved loans: a proxy for the price of past credit
       AVG(IF(contract_status = 'approved', amt_annuity * cnt_payment / NULLIF(amt_credit, 0), NULL)) AS prev_repay_ratio,
       AVG(IF(contract_status = 'approved', amt_application / NULLIF(amt_credit, 0), NULL))          AS prev_app_to_credit
FROM curated.previous_application
WHERE flag_last_appl_per_contract = 'Y'
GROUP BY sk_id_curr;

-- Installment behaviour. installments_payments has one row per PAYMENT, so a
-- split payment repeats the instalment amount: collapse to one row per
-- instalment first. Unpaid past instalments (no payment date) count as late.
DROP TABLE IF EXISTS features.installments_agg;
CREATE TABLE features.installments_agg STORED AS ORC AS
WITH inst AS (
  SELECT sk_id_curr, sk_id_prev, num_instalment_version, num_instalment_number,
         MAX(days_instalment) AS due, MAX(amt_instalment) AS due_amt,
         SUM(COALESCE(amt_payment, 0)) AS paid, MAX(days_entry_payment) AS paid_day,
         MAX(years_back) AS years_back
  FROM curated.installments
  GROUP BY sk_id_curr, sk_id_prev, num_instalment_version, num_instalment_number
),
r AS (
  SELECT *, IF(paid_day IS NULL, 30.0, GREATEST(paid_day - due, 0)) AS days_late,
         ROW_NUMBER() OVER (PARTITION BY sk_id_curr ORDER BY due DESC) AS rn
  FROM inst
)
SELECT sk_id_curr,
       COUNT(*)                                                        AS inst_n,
       AVG(IF(days_late > 0, 1, 0))                                    AS inst_share_late,
       AVG(days_late)                                                  AS inst_mean_days_late,
       MAX(IF(years_back = 0, days_late, NULL))                        AS inst_max_days_late_12m,
       AVG(IF(rn <= 20, days_late, NULL))                              AS inst_dpd_last20,
       AVG(IF(rn <= 20, GREATEST(due - COALESCE(paid_day, due), 0), NULL)) AS inst_days_early_last20,
       SUM(paid) / NULLIF(SUM(due_amt), 0)                             AS inst_paid_ratio,
       AVG(IF(rn <= 20, due_amt - paid, NULL))                         AS inst_underpay_last20
FROM r
GROUP BY sk_id_curr;

-- Final applicant table.
DROP TABLE IF EXISTS features.applicant_features;
CREATE TABLE features.applicant_features STORED AS ORC AS
SELECT a.sk_id_curr, a.target, a.contract_type,
       -- debt ratios
       a.amt_credit / NULLIF(a.amt_income_total, 0)                          AS credit_to_income,
       a.amt_annuity / NULLIF(a.amt_income_total, 0)                         AS annuity_to_income,
       a.amt_credit / NULLIF(a.amt_goods_price, 0)                           AS credit_to_goods,
       a.amt_credit / NULLIF(a.amt_annuity, 0)                               AS credit_to_annuity,
       (COALESCE(bu.bur_active_debt, 0) + a.amt_credit) / NULLIF(a.amt_income_total, 0) AS total_debt_to_income,
       bu.bur_active_debt / NULLIF(bu.bur_active_credit, 0)                  AS bureau_utilization,
       a.amt_income_total, a.amt_credit, a.amt_annuity,
       -- tenure / antiquity
       -a.days_birth / 365.25                                                AS age_years,
       -a.days_employed / 365.25                                             AS employment_years,
       a.days_employed / a.days_birth                                        AS employed_share_of_life,
       IF(a.days_employed IS NULL, 1, 0)                                     AS not_employed_flag,
       -a.days_id_publish / 365.25                                           AS id_age_years,
       -a.days_registration / 365.25                                         AS registration_years,
       -a.days_last_phone_change / 365.25                                    AS phone_age_years,
       bu.bur_history_years, bu.bur_years_since_last_loan, bu.bur_active_years_to_end,
       -- delinquency
       bd.bb_worst_dpd_bucket_12m, bd.bb_share_months_late_12m, bd.bb_worst_dpd_bucket_ever, bd.bb_ever_30dpd,
       bu.bur_max_days_overdue_now, bu.bur_overdue_amount, bu.bur_n_bad_debt, bu.bur_active_overdue_ratio,
       ia.inst_share_late, ia.inst_mean_days_late, ia.inst_max_days_late_12m, ia.inst_paid_ratio,
       ia.inst_dpd_last20, ia.inst_days_early_last20, ia.inst_underpay_last20,
       pa.prev_years_since_refusal, pa.prev_years_since_last_app, pa.prev_repay_ratio, pa.prev_app_to_credit,
       -- activity
       COALESCE(bu.bur_n_loans, 0) AS bur_n_loans, COALESCE(bu.bur_n_active, 0) AS bur_n_active,
       COALESCE(pa.prev_n_apps, 0) AS prev_n_apps, pa.prev_refusal_rate, COALESCE(pa.prev_n_approved, 0) AS prev_n_approved,
       -- applicant profile
       a.ext_source_1, a.ext_source_2, a.ext_source_3,
       -- external scores: mean of the available ones, the worst one, and 2 x 3
       (COALESCE(a.ext_source_1, 0) + COALESCE(a.ext_source_2, 0) + COALESCE(a.ext_source_3, 0))
         / NULLIF(IF(a.ext_source_1 IS NULL, 0, 1) + IF(a.ext_source_2 IS NULL, 0, 1) + IF(a.ext_source_3 IS NULL, 0, 1), 0) AS ext_mean,
       IF(COALESCE(a.ext_source_1, a.ext_source_2, a.ext_source_3) IS NULL, NULL,
          LEAST(COALESCE(a.ext_source_1, 1.0), COALESCE(a.ext_source_2, 1.0), COALESCE(a.ext_source_3, 1.0))) AS ext_min,
       a.ext_source_2 * a.ext_source_3                                       AS ext_23_prod,
       a.own_car_age, a.region_rating_client_w_city, a.def_30_cnt_social_circle, a.amt_req_credit_bureau_year,
       a.region_rating_client, a.cnt_children,
       a.name_income_type, a.name_education_type, a.name_family_status, a.name_housing_type,
       a.occupation_type, a.flag_own_car, a.flag_own_realty
FROM curated.applicant a
LEFT JOIN features.bureau_agg bu       ON a.sk_id_curr = bu.sk_id_curr
LEFT JOIN features.bureau_delinquency bd ON a.sk_id_curr = bd.sk_id_curr
LEFT JOIN features.previous_agg pa     ON a.sk_id_curr = pa.sk_id_curr
LEFT JOIN features.installments_agg ia ON a.sk_id_curr = ia.sk_id_curr;
