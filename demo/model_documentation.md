# RiskLens model documentation

## Data and validation
Training applicants: 215,257; hold-out applicants: 92,254. Default rate: 8.07% in training and 8.07% in the hold-out. Features are built in Hive on HDFS from five Home Credit tables (application, bureau, bureau balance, previous applications, installments).

## Model performance on the hold-out
Scorecard: AUC 0.746, Gini 0.491, KS 0.371. LightGBM challenger: AUC 0.777, Gini 0.554, KS 0.419.

## Score scaling and risk bands
Points scale: 600 points at good:bad odds of 50:1, and 20 more points double the odds. Risk bands on the scorecard PD: low: PD < 4%; moderate: PD < 8%; high: PD < 16%; very high: PD >= 16%.

## Purpose and scope
RiskLens estimates the probability that a consumer loan applicant will have payment difficulties
(the target as Home Credit defines it, with X and Y left undisclosed by the data provider: a payment more than X days late on at least one of the first Y installments).
The scorecard is the decision model. LightGBM is a challenger used for benchmarking and as a
second explanation (SHAP). The assistant explains a decision; it never changes it.

## How to read a reason code
Every scorecard characteristic gives points; the total is the score. Higher score means lower risk.
A reason code is a characteristic where the applicant got fewer points than the best possible
attribute of that characteristic. "points_lost" = best attainable points minus the applicant's points.
The characteristics with the largest points lost are the main reasons for a low score.
effect_vs_average tells whether the applicant's bin is riskier (WoE < 0, increases_risk) or safer
(WoE > 0, decreases_risk) than the average applicant. A characteristic can lose points against the best
bin and still be safer than average.

## How to read SHAP values
SHAP values come from the LightGBM challenger and are in log-odds of default.
Positive SHAP raises the estimated risk, negative SHAP lowers it. They are additive: the sum of all
SHAP values plus the model base value gives the challenger's log-odds for that applicant.
SHAP shows association inside the model, not causation.

## Weight of Evidence and Information Value
WoE of a bin = ln(share of all good applicants in the bin / share of all bad applicants in the bin).
Positive WoE means the bin is safer than average, negative WoE riskier than average.
Information Value (IV) = sum over bins of (share good - share bad) x WoE.
Rule of thumb: IV < 0.02 useless, 0.02-0.1 weak, 0.1-0.3 medium, 0.3-0.5 strong, > 0.5 check for leakage.

## Fairness and excluded attributes
Gender (code_gender) is never a model input and must not be used to explain a decision.
Explanations must not mention gender, age discrimination or any protected attribute as a reason
beyond what the model actually uses. Age enters only as a scorecard characteristic.

## Limitations
Home Credit has no application date, so validation uses a stratified random hold-out, not an
out-of-time sample. Population drift is not measured. External scores (ext_source_1..3) are
opaque third-party scores. Explanations describe the model, not the applicant's true creditworthiness.

## What the assistant must not do
Do not invent numbers. Do not promise approval or give financial advice. Do not cite features that are
not in the fact sheet. Recommend human review for borderline cases.

## Variable selection
Candidates with IV below 0.02 were dropped, then of every pair of WoE columns correlated above 0.7 the one with lower IV was dropped, then characteristics with a coefficient of the wrong sign. Selected characteristics (15): ext_mean, ext_source_3, ext_source_1, employment_years, bur_years_since_last_loan, inst_dpd_last20, inst_max_days_late_12m, bur_history_years, occupation_type, credit_to_goods, prev_refusal_rate, prev_years_since_refusal, bureau_utilization, name_income_type, name_education_type. Excluded by policy: code_gender. Dropped: 45 candidates.

## Characteristic ext_mean
Mean of the available external credit scores (0 to 1, higher is safer). Family: external. Information Value 0.619. Coefficient -0.708. Points range 12 to 67.3.
Bins (bin: points, default rate, share of applicants):
- <= 0.304: 12 points, default rate 23.1%, 10.0% of applicants
- (0.304, 0.384]: 23.5 points, default rate 14.6%, 10.0% of applicants
- (0.384, 0.439]: 31.7 points, default rate 10.3%, 10.0% of applicants
- (0.439, 0.484]: 37.6 points, default rate 7.9%, 10.0% of applicants
- (0.484, 0.525]: 41.2 points, default rate 6.7%, 10.0% of applicants
- (0.525, 0.564]: 45.8 points, default rate 5.4%, 10.0% of applicants
- (0.564, 0.603]: 52.1 points, default rate 4.0%, 10.0% of applicants
- (0.603, 0.644]: 54.1 points, default rate 3.7%, 10.0% of applicants
- (0.644, 0.693]: 58.9 points, default rate 2.9%, 10.0% of applicants
- > 0.693: 67.3 points, default rate 2.0%, 10.0% of applicants
- MISSING: 36.1 points, default rate 8.1%, 0.1% of applicants

## Characteristic ext_source_3
External credit score 3 (0 to 1, higher is safer). Family: external. Information Value 0.336. Coefficient -0.237. Points range 30 to 43.9.
Bins (bin: points, default rate, share of applicants):
- <= 0.228: 30 points, default rate 20.1%, 8.0% of applicants
- (0.228, 0.33]: 33.7 points, default rate 12.6%, 8.1% of applicants
- (0.33, 0.407]: 35.9 points, default rate 9.6%, 7.9% of applicants
- (0.407, 0.474]: 37.2 points, default rate 8.0%, 8.0% of applicants
- (0.474, 0.564]: 39.2 points, default rate 6.1%, 12.2% of applicants
- (0.564, 0.618]: 40.8 points, default rate 4.9%, 8.1% of applicants
- (0.618, 0.669]: 41.5 points, default rate 4.5%, 8.0% of applicants
- (0.669, 0.719]: 42.5 points, default rate 3.8%, 7.8% of applicants
- > 0.719: 43.9 points, default rate 3.2%, 12.0% of applicants
- MISSING: 36.1 points, default rate 9.3%, 19.9% of applicants

## Characteristic ext_source_1
External credit score 1 (0 to 1, higher is safer). Family: external. Information Value 0.147. Coefficient -0.118. Points range 34.5 to 40.8.
Bins (bin: points, default rate, share of applicants):
- <= 0.257: 34.5 points, default rate 16.0%, 6.5% of applicants
- (0.257, 0.404]: 36.6 points, default rate 9.5%, 8.7% of applicants
- (0.404, 0.506]: 37.7 points, default rate 6.9%, 6.5% of applicants
- (0.506, 0.641]: 38.5 points, default rate 5.6%, 8.7% of applicants
- (0.641, 0.746]: 39.7 points, default rate 4.0%, 6.5% of applicants
- > 0.746: 40.8 points, default rate 2.9%, 6.5% of applicants
- MISSING: 37 points, default rate 8.5%, 56.4% of applicants

## Characteristic employment_years
Years in current employment (missing if not employed). Family: tenure. Information Value 0.111. Coefficient -0.396. Points range 32.9 to 43.5.
Bins (bin: points, default rate, share of applicants):
- <= 1.68: 32.9 points, default rate 11.3%, 16.4% of applicants
- (1.68, 2.51]: 33.1 points, default rate 11.1%, 8.2% of applicants
- (2.51, 3.95]: 34.3 points, default rate 10.1%, 12.3% of applicants
- (3.95, 5.12]: 35.7 points, default rate 9.0%, 8.2% of applicants
- (5.12, 6.73]: 37.2 points, default rate 8.0%, 8.2% of applicants
- (6.73, 8.69]: 38.9 points, default rate 7.0%, 8.2% of applicants
- (8.69, 12.0]: 40.5 points, default rate 6.1%, 8.2% of applicants
- > 12.0: 43.5 points, default rate 4.8%, 12.3% of applicants
- MISSING: 41.8 points, default rate 5.5%, 18.0% of applicants

## Characteristic bur_years_since_last_loan
Years since the most recent bureau loan was opened. Family: tenure. Information Value 0.0817. Coefficient -0.201. Points range 34.3 to 39.4.
Bins (bin: points, default rate, share of applicants):
- <= 0.183: 34.3 points, default rate 12.5%, 8.7% of applicants
- (0.183, 0.32]: 36.1 points, default rate 9.6%, 8.5% of applicants
- (0.32, 0.627]: 36.6 points, default rate 8.8%, 17.2% of applicants
- (0.627, 0.939]: 37.8 points, default rate 7.3%, 12.8% of applicants
- (0.939, 1.7]: 38.7 points, default rate 6.3%, 17.1% of applicants
- > 1.7: 39.4 points, default rate 5.6%, 21.4% of applicants
- MISSING: 35.7 points, default rate 10.2%, 14.4% of applicants

## Characteristic inst_dpd_last20
Average days late over the last 20 installments. Family: delinquency. Information Value 0.0812. Coefficient -0.473. Points range 29.7 to 41.4.
Bins (bin: points, default rate, share of applicants):
- <= 0: 40.1 points, default rate 6.6%, 56.9% of applicants
- (0, 0.1]: 36.9 points, default rate 8.2%, 6.2% of applicants
- (0.1, 0.333]: 35.3 points, default rate 9.1%, 8.2% of applicants
- (0.333, 0.55]: 34.3 points, default rate 9.8%, 5.1% of applicants
- (0.55, 1.65]: 32.4 points, default rate 11.1%, 9.1% of applicants
- > 1.65: 29.7 points, default rate 13.2%, 9.4% of applicants
- MISSING: 41.4 points, default rate 6.0%, 5.2% of applicants

## Characteristic inst_max_days_late_12m
Most days late on an installment in the last year. Family: delinquency. Information Value 0.0804. Coefficient -0.445. Points range 27.7 to 39.8.
Bins (bin: points, default rate, share of applicants):
- <= 0: 39.8 points, default rate 6.7%, 50.3% of applicants
- (0, 2]: 34.9 points, default rate 9.5%, 7.2% of applicants
- (2, 5]: 32.9 points, default rate 10.9%, 6.4% of applicants
- > 5: 27.7 points, default rate 15.5%, 6.7% of applicants
- MISSING: 37.6 points, default rate 7.8%, 29.4% of applicants

## Characteristic bur_history_years
Length of credit history in the bureau, years. Family: tenure. Information Value 0.0777. Coefficient -0.21. Points range 34.3 to 39.4.
Bins (bin: points, default rate, share of applicants):
- <= 1.36: 34.3 points, default rate 12.3%, 8.6% of applicants
- (1.36, 2.35]: 35.7 points, default rate 10.0%, 8.6% of applicants
- (2.35, 3.69]: 36.6 points, default rate 8.8%, 12.8% of applicants
- (3.69, 4.51]: 37.4 points, default rate 7.8%, 8.6% of applicants
- (4.51, 5.63]: 38.2 points, default rate 6.9%, 8.6% of applicants
- (5.63, 6.55]: 38.8 points, default rate 6.3%, 8.6% of applicants
- (6.55, 7.69]: 39.1 points, default rate 6.0%, 21.4% of applicants
- > 7.69: 39.4 points, default rate 5.7%, 8.5% of applicants
- MISSING: 35.6 points, default rate 10.2%, 14.4% of applicants

## Characteristic occupation_type
Occupation. Family: profile. Information Value 0.0742. Coefficient -0.385. Points range 33 to 40.8.
Bins (bin: points, default rate, share of applicants):
- Accountants | Core staff | High skill tech staff | Managers: 40.8 points, default rate 5.9%, 22.9% of applicants
- MISSING | Medicine staff: 39.5 points, default rate 6.6%, 34.1% of applicants
- Cleaning staff | Sales staff: 35.2 points, default rate 9.4%, 12.0% of applicants
- Cooking staff | Laborers | OTHER: 33.9 points, default rate 10.5%, 22.8% of applicants
- Drivers | Security staff: 33 points, default rate 11.3%, 8.2% of applicants

## Characteristic credit_to_goods
Loan amount divided by the price of the goods financed. Family: debt. Information Value 0.0716. Coefficient -0.699. Points range 27 to 41.8.
Bins (bin: points, default rate, share of applicants):
- <= 1.08: 41.8 points, default rate 6.5%, 40.0% of applicants
- (1.08, 1.13]: 41.2 points, default rate 6.7%, 18.6% of applicants
- (1.13, 1.17]: 36.3 points, default rate 8.4%, 11.4% of applicants
- (1.17, 1.2]: 34.9 points, default rate 8.9%, 9.0% of applicants
- (1.2, 1.28]: 30.6 points, default rate 10.9%, 11.3% of applicants
- > 1.28: 27 points, default rate 12.7%, 9.7% of applicants
- MISSING: 35.2 points, default rate 8.6%, 0.1% of applicants

## Characteristic prev_refusal_rate
Share of previous Home Credit applications that were refused. Family: delinquency. Information Value 0.0638. Coefficient -0.357. Points range 31.5 to 40.6.
Bins (bin: points, default rate, share of applicants):
- <= 0: 38.6 points, default rate 7.1%, 62.5% of applicants
- (0, 0.2]: 37.6 points, default rate 7.8%, 10.9% of applicants
- (0.2, 0.333]: 34.8 points, default rate 10.0%, 10.5% of applicants
- > 0.333: 31.5 points, default rate 13.2%, 10.7% of applicants
- MISSING: 40.6 points, default rate 5.9%, 5.4% of applicants

## Characteristic prev_years_since_refusal
Years since the last refused Home Credit application. Family: delinquency. Information Value 0.0582. Coefficient -0.252. Points range 33.5 to 38.3.
Bins (bin: points, default rate, share of applicants):
- <= 0.663: 33.5 points, default rate 12.6%, 9.7% of applicants
- (0.663, 1.76]: 34.8 points, default rate 10.9%, 11.2% of applicants
- > 1.76: 37.5 points, default rate 7.8%, 11.2% of applicants
- MISSING: 38.3 points, default rate 7.0%, 67.9% of applicants

## Characteristic bureau_utilization
Active bureau debt divided by active bureau credit limit. Family: debt. Information Value 0.0581. Coefficient -0.421. Points range 31.5 to 41.8.
Bins (bin: points, default rate, share of applicants):
- <= 0: 41.8 points, default rate 5.7%, 9.9% of applicants
- (0, 0.526]: 39.6 points, default rate 6.7%, 21.5% of applicants
- (0.526, 0.638]: 38.4 points, default rate 7.3%, 7.0% of applicants
- (0.638, 0.734]: 37.5 points, default rate 7.9%, 7.0% of applicants
- (0.734, 0.824]: 35.9 points, default rate 8.9%, 7.0% of applicants
- (0.824, 0.905]: 33.3 points, default rate 10.8%, 7.0% of applicants
- > 0.905: 31.5 points, default rate 12.3%, 10.4% of applicants
- MISSING: 37.6 points, default rate 7.8%, 30.4% of applicants

## Characteristic name_income_type
Income type (working, pensioner, ...). Family: profile. Information Value 0.0559. Coefficient -0.219. Points range 36 to 39.7.
Bins (bin: points, default rate, share of applicants):
- Pensioner: 39.7 points, default rate 5.5%, 18.0% of applicants
- State servant: 39.5 points, default rate 5.7%, 7.1% of applicants
- Commercial associate: 37.7 points, default rate 7.4%, 23.4% of applicants
- OTHER | Working: 36 points, default rate 9.6%, 51.6% of applicants

## Characteristic name_education_type
Highest education level. Family: profile. Information Value 0.0495. Coefficient -0.534. Points range 35.4 to 43.9.
Bins (bin: points, default rate, share of applicants):
- Higher education | OTHER: 43.9 points, default rate 5.4%, 24.4% of applicants
- Incomplete higher | Lower secondary | Secondary / secondary special: 35.4 points, default rate 9.0%, 75.6% of applicants
