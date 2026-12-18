-- Curated layer: typed ORC tables, partitioned so that recency windows and
-- product filters prune whole HDFS directories instead of scanning everything.
SET hive.exec.dynamic.partition=true;
SET hive.exec.dynamic.partition.mode=nonstrict;
SET hive.exec.max.dynamic.partitions=2000;
SET hive.exec.max.dynamic.partitions.pernode=2000;
CREATE DATABASE IF NOT EXISTS curated;

-- Applicants, partitioned by product. ("application" is a reserved word in Hive 4.)
DROP TABLE IF EXISTS curated.applicant;
CREATE TABLE curated.applicant (
  sk_id_curr BIGINT, target INT,
  code_gender STRING, flag_own_car STRING, flag_own_realty STRING, cnt_children INT,
  amt_income_total DOUBLE, amt_credit DOUBLE, amt_annuity DOUBLE, amt_goods_price DOUBLE,
  name_income_type STRING, name_education_type STRING, name_family_status STRING,
  name_housing_type STRING, occupation_type STRING, region_rating_client INT,
  days_birth INT, days_employed INT, days_registration DOUBLE, days_id_publish INT,
  days_last_phone_change DOUBLE,
  ext_source_1 DOUBLE, ext_source_2 DOUBLE, ext_source_3 DOUBLE,
  own_car_age DOUBLE, region_rating_client_w_city INT, def_30_cnt_social_circle DOUBLE,
  amt_req_credit_bureau_year DOUBLE
) PARTITIONED BY (contract_type STRING) STORED AS ORC;

INSERT OVERWRITE TABLE curated.applicant PARTITION (contract_type)
SELECT CAST(sk_id_curr AS BIGINT), CAST(target AS INT),
       code_gender, flag_own_car, flag_own_realty, CAST(cnt_children AS INT),
       CAST(amt_income_total AS DOUBLE), CAST(amt_credit AS DOUBLE),
       CAST(amt_annuity AS DOUBLE), CAST(amt_goods_price AS DOUBLE),
       name_income_type, name_education_type, name_family_status,
       name_housing_type, NULLIF(occupation_type, ''), CAST(region_rating_client AS INT),
       CAST(days_birth AS INT),
       -- 365243 is Home Credit's placeholder for "not employed / pensioner"
       CASE WHEN CAST(days_employed AS INT) = 365243 THEN NULL ELSE CAST(days_employed AS INT) END,
       CAST(days_registration AS DOUBLE), CAST(days_id_publish AS INT),
       CAST(days_last_phone_change AS DOUBLE),
       CAST(ext_source_1 AS DOUBLE), CAST(ext_source_2 AS DOUBLE), CAST(ext_source_3 AS DOUBLE),
       CAST(own_car_age AS DOUBLE), CAST(region_rating_client_w_city AS INT),
       CAST(def_30_cnt_social_circle AS DOUBLE), CAST(amt_req_credit_bureau_year AS DOUBLE),
       regexp_replace(lower(name_contract_type), ' ', '_') AS contract_type
FROM raw.application_train;

-- Credit bureau loans, partitioned by status.
DROP TABLE IF EXISTS curated.bureau;
CREATE TABLE curated.bureau (
  sk_id_curr BIGINT, sk_id_bureau BIGINT, credit_type STRING,
  days_credit INT, credit_day_overdue INT, days_credit_enddate DOUBLE,
  amt_credit_max_overdue DOUBLE, cnt_credit_prolong INT,
  amt_credit_sum DOUBLE, amt_credit_sum_debt DOUBLE, amt_credit_sum_overdue DOUBLE
) PARTITIONED BY (credit_active STRING) STORED AS ORC;

INSERT OVERWRITE TABLE curated.bureau PARTITION (credit_active)
SELECT CAST(sk_id_curr AS BIGINT), CAST(sk_id_bureau AS BIGINT), credit_type,
       CAST(days_credit AS INT), CAST(credit_day_overdue AS INT), CAST(days_credit_enddate AS DOUBLE),
       CAST(amt_credit_max_overdue AS DOUBLE), CAST(cnt_credit_prolong AS INT),
       CAST(amt_credit_sum AS DOUBLE), CAST(amt_credit_sum_debt AS DOUBLE),
       CAST(amt_credit_sum_overdue AS DOUBLE),
       regexp_replace(lower(credit_active), ' ', '_')
FROM raw.bureau;

-- Monthly bureau status, partitioned by how many years back the month is
-- (0 = last 12 months). Recent-delinquency features read one partition.
DROP TABLE IF EXISTS curated.bureau_balance;
CREATE TABLE curated.bureau_balance (
  sk_id_bureau BIGINT, months_balance INT, status STRING, dpd_bucket INT
) PARTITIONED BY (years_back INT) STORED AS ORC;

INSERT OVERWRITE TABLE curated.bureau_balance PARTITION (years_back)
SELECT CAST(sk_id_bureau AS BIGINT), CAST(months_balance AS INT), status,
       -- status 1..5 = 1-30, 31-60, 61-90, 91-120, 120+ days past due; 0/C/X = none
       CASE WHEN status IN ('1','2','3','4','5') THEN CAST(status AS INT) ELSE 0 END,
       CAST(floor(-CAST(months_balance AS INT) / 12) AS INT)
FROM raw.bureau_balance;

DROP TABLE IF EXISTS curated.previous_application;
CREATE TABLE curated.previous_application (
  sk_id_prev BIGINT, sk_id_curr BIGINT, name_contract_type STRING,
  amt_application DOUBLE, amt_credit DOUBLE, amt_annuity DOUBLE, cnt_payment INT,
  days_decision INT, days_first_due DOUBLE, flag_last_appl_per_contract STRING
) PARTITIONED BY (contract_status STRING) STORED AS ORC;

INSERT OVERWRITE TABLE curated.previous_application PARTITION (contract_status)
SELECT CAST(sk_id_prev AS BIGINT), CAST(sk_id_curr AS BIGINT), name_contract_type,
       CAST(amt_application AS DOUBLE), CAST(amt_credit AS DOUBLE), CAST(amt_annuity AS DOUBLE),
       CAST(CAST(cnt_payment AS DOUBLE) AS INT), CAST(days_decision AS INT),
       CASE WHEN CAST(days_first_due AS DOUBLE) = 365243 THEN NULL ELSE CAST(days_first_due AS DOUBLE) END,
       flag_last_appl_per_contract,
       regexp_replace(lower(name_contract_status), ' ', '_')
FROM raw.previous_application;

-- Installment payments, partitioned by years back of the due date.
DROP TABLE IF EXISTS curated.installments;
CREATE TABLE curated.installments (
  sk_id_prev BIGINT, sk_id_curr BIGINT, num_instalment_version INT, num_instalment_number INT,
  days_instalment DOUBLE, days_entry_payment DOUBLE,
  amt_instalment DOUBLE, amt_payment DOUBLE
) PARTITIONED BY (years_back INT) STORED AS ORC;

INSERT OVERWRITE TABLE curated.installments PARTITION (years_back)
SELECT CAST(sk_id_prev AS BIGINT), CAST(sk_id_curr AS BIGINT),
       CAST(CAST(num_instalment_version AS DOUBLE) AS INT), CAST(CAST(num_instalment_number AS DOUBLE) AS INT),
       CAST(days_instalment AS DOUBLE), CAST(days_entry_payment AS DOUBLE),
       CAST(amt_instalment AS DOUBLE), CAST(amt_payment AS DOUBLE),
       CAST(floor(-CAST(days_instalment AS DOUBLE) / 365) AS INT)
FROM raw.installments_payments;
