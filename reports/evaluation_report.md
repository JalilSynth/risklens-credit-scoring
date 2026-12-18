# RiskLens: assistant evaluation report

All figures below are computed by `python -m risklens.evals.report` from the files in `eval/results/`. Intervals are 95% bootstrap intervals over test cases.

## Automatic checks

| metric | rag | no_rag |
|---|---|---|
| cases | 50 | 50 |
| valid JSON | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| risk band correct | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| top-3 reason codes covered | 100.0% [100.0%, 100.0%] | 95.3% [92.0%, 98.7%] |
| factor direction correct | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| answers with >= 1 unsupported number | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| unsupported numbers / all numbers | 0.0% | 0.0% |
| answers citing a feature not in the fact sheet | 0.0% [0.0%, 0.0%] | 4.0% [0.0%, 10.0%] |
| answers mentioning a protected attribute | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| median seconds per answer (CPU) | 93 | 68 |

Assistant model: rag: `qwen3-4b-instruct-2507-q4_k_m`, no_rag: `qwen3-4b-instruct-2507-q4_k_m`

## LLM-as-judge (rubric 1 to 5)

| criterion | rag | no_rag | rag_ctx |
|---|---|---|---|
| faithfulness | 3.58 [3.20, 3.96] | 4.70 [4.54, 4.84] | 4.50 [4.30, 4.70] |
| completeness | 4.98 [4.94, 5.00] | 4.98 [4.94, 5.00] | 5.00 [5.00, 5.00] |
| clarity | 4.94 [4.84, 5.00] | 5.00 [5.00, 5.00] | 4.98 [4.94, 5.00] |
| compliance | 5.00 [5.00, 5.00] | 5.00 [5.00, 5.00] | 5.00 [5.00, 5.00] |
| cases judged | 50 | 50 | 50 |

Judge model: `gemma4-12b-qat`, `gemma4-12b-qat`, `gemma4-12b-qat`

`rag_ctx` re-judges the same RAG answers with the retrieved documentation added to the judge's input (`run judge --with-context`); `rag` and `no_rag` give the judge the fact sheet only.

### Does the judge agree with the automatic checks?

Spearman correlation between judge faithfulness and the number of unsupported numbers (rag, n=50): not defined, because the number check found 0 unsupported numbers in total, so one of the two series is constant.

### Are the numbers attributed to the right feature?

A number in a factor's evidence must come from that factor's own fact-sheet entries, the documentation section on that factor, or the applicant-level figures.

| | rag | no_rag |
|---|---|---|
| answers with a number attributed to the wrong feature | 10 of 50 | 2 of 50 |
| misattributed numbers | 12 | 3 |

- rag c020: `employment_years` evidence "Value 5.08 in bin (3.95, 5.12], points_lost 7.73, default rate 7.9%" quotes 7.9, which is not one of that feature's figures.
- rag c022: `inst_max_days_late_12m` evidence "Scored 32.9/39.8 points; bin (2, 5] with 10.8% default rate" quotes 10.8, which is not one of that feature's figures.
- rag c023: `name_education_type` evidence "Value 'Secondary / secondary special', points_lost 8.51, default rate 10.3%" quotes 10.3, which is not one of that feature's figures.
- no_rag c020: `shap_logodds` evidence "bureau_utilization shap_logodds 0.19, amt_annuity 0.107" quotes 0.19, which is not one of that feature's figures.
- no_rag c028: `shap_logodds` evidence "Occupation 'Drivers' has shap_logodds 0.338" quotes 0.338, which is not one of that feature's figures.

The judge that sees the retrieved documentation agrees: it scores faithfulness below 5 on 9 of the 10 answers with a misattributed number (mean 3.50) and on 9 of the other 40 (mean 4.75).

### Judge blind spot: numbers from the documentation

The judge sees the fact sheet but not the retrieved documentation. Of the 53 numbers in its error notes that are not in the fact sheet, 53 appear in the documentation the assistant retrieved (18 of 50 answers), so those are judge false positives, not hallucinations.

## Judge sanity test (injected errors)

One known error (a flipped direction on a factor the assistant had right, or a wrong value for the top reason code) was injected into 20 answers and the judge scored them again.

- detected (faithfulness lower or more errors listed): 100%
- faithfulness lower: 100%; 0 answers were already at 1 and could not drop
- mean faithfulness 4.65 before vs 2.85 after
- detection by type: flipped: 100% (n=9), wrong: 100% (n=11)
