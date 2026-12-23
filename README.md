# RiskLens

**Credit scoring on Hadoop/Hive, a classic WoE scorecard benchmarked against LightGBM, and an LLM assistant
that explains each credit decision, evaluated before anyone trusts it.**

Built on the public [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data
(307,511 applicants, five tables, 44 million rows). Everything runs locally and for free: Docker, open-weight
models, no paid API.

> Every figure in this README is produced by code (`scripts/render_results.py`, `python -m risklens.evals.report`).
> None is typed by hand.

![architecture](docs/architecture.png)

**Demo video** (80 s, silent walkthrough of the Streamlit app): [docs/demo.mp4](docs/demo.mp4).
Notebooks: [Hive and features](notebooks/01_hive_features.ipynb),
[scorecard vs LightGBM](notebooks/02_scorecard_vs_lightgbm.ipynb),
[assistant evaluation](notebooks/03_assistant_evaluation.ipynb).

## What it shows

| Area | What is in the repo |
|---|---|
| Big data | HDFS + Hive 4 in Docker. Raw external tables, typed **ORC tables partitioned** by product, status and recency, and **HiveQL feature engineering** (delinquency, debt ratios, tenure). Partition pruning is verified with `EXPLAIN DEPENDENCY`. |
| Credit risk | **WoE/IV scorecard**: monotonic binning written from scratch, IV and correlation filters, unpenalized logistic regression with a sign check, **PDO points scaling** and **reason codes**. **LightGBM** challenger. **AUC, Gini, KS** with bootstrap intervals and a paired AUC test. |
| SAS | `sas/risklens_scorecard.sas` replicates the logistic step, hold-out AUC and KS in SAS OnDemand for Academics on the same WoE data. |
| LLM | An assistant that explains a score from a **fact sheet** (reason codes + SHAP) and **hybrid RAG** (BM25 + EmbeddingGemma) over the model documentation. Qwen3 4B served with llama.cpp, JSON output. |
| LLM evaluation | 50 test cases with expected answers, **automatic faithfulness checks** (band, reason-code coverage, direction, unsupported numbers, numbers quoted for the wrong feature, protected attributes), **LLM-as-judge** (Gemma 4 12B, written rubric), a **judge sanity test with injected errors**, a measured judge blind spot, a RAG ablation and a **human rating** sheet with agreement metrics. |
| Demo | Streamlit app: score, reason codes, SHAP, explanation, evaluation panel and a rating tab. |

## Results

<!-- results:start -->
### Models (hold-out)

Home Credit `application_train` with bureau, bureau balance, previous applications and installments. 215,257 applicants to train, 92,254 held out (stratified random split; the data has no application date, so an out-of-time test is not possible). Default rate 8.07%.

| model | AUC (95% bootstrap CI) | Gini | KS |
|---|---|---|---|
| WoE scorecard (logistic, points) | 0.746 (0.739 to 0.751) | 0.491 | 0.371 |
| LightGBM challenger | 0.777 (0.772 to 0.783) | 0.554 | 0.419 |

LightGBM gains +0.032 AUC over the scorecard (paired bootstrap 95% CI +0.029 to +0.035). The scorecard keeps 15 characteristics and every one of them can be read as a points table. Riskiest score decile default rate: 25.6%; safest: 1.5%.

![ROC and deciles](docs/models.png)

Strongest characteristics by Information Value: `ext_mean` 0.619, `ext_23_prod` 0.494, `ext_min` 0.472, `ext_source_3` 0.336, `ext_source_2` 0.317, `ext_source_1` 0.147, `employment_years` 0.111, `employed_share_of_life` 0.087.

### Assistant evaluation (50 hold-out applicants, stratified by score decile)

Assistant: Qwen3-4B-Instruct (Q4_K_M, llama.cpp on 4 CPU cores). Judge: Gemma 4 12B QAT, another model family. Expected answers are derived from the models, not written by hand.

| | with RAG | without RAG |
|---|---|---|
| valid JSON | 100% | 100% |
| risk band correct | 100% | 100% |
| top-3 reason codes covered | 100% | 95% |
| factor direction correct | 100% | 100% |
| answers with an unsupported number | 0% | 0% |
| answers naming a feature not in the fact sheet | 0% | 4% |
| answers quoting a real number for the wrong feature | 10 of 50 | 2 of 50 |
| judge faithfulness, 1-5 | 3.58 (4.50 when the judge also sees the retrieved documentation) | 4.70 |

- **The judge is tested too.** One known error was planted in 20 answers; the judge caught 100% of them (mean faithfulness 4.65 to 2.85).
- **And its blind spot is measured.** Given only the fact sheet, the judge flagged 53 numbers as unsupported in 18 of 50 RAG answers; all 53 were in the documentation the assistant retrieved. That is why RAG looks less faithful to a judge that cannot see the retrieved text.
- **What RAG costs.** RAG brings bin default rates into the answers, and some are quoted for the wrong bin or feature (for example 10.3% for an education bin whose rate is 9.0%). The plain number check misses these because the figure exists somewhere in the retrieved text; the attribution check ties each number to its own feature and catches them.
- Human ratings: `eval/human_ratings.csv` (20 cases) feeds the judge vs human agreement table.

Every number with its 95% interval: [reports/evaluation_report.md](reports/evaluation_report.md).

### Independent validation and runtime controls

[validador-genai-mrm](https://github.com/JalilSynth/validador-genai-mrm) validated the explainer against a
pre-registered plan. The answers were good on clean input, but text typed into an applicant field could steer
them, and so could a poisoned documentation section. The evaluation above still scores the raw model. Live mode
in the app now calls `explain_guarded` (`src/risklens/guard.py`), which adds three controls:

- **Category filter before the prompt.** A text value reaches the LLM only if it is a category of the
  scorecard's own binning table; anything else becomes `OTHER (unlisted value)`, the same rule the scorecard applies.
- **Answer guard.** The band always comes from the scorecard. A factor whose evidence quotes another factor's
  number gets a template sentence from the fact sheet. Wording that mentions approval is replaced. Human review
  is set by rule (high or very high band, or any control fired): the model can ask for review but cannot switch it off.
- **Pinned documentation.** `docs/model_documentation.md.sha256` is written by `risklens.modeldoc`, and the app
  refuses the file if it changed.

Same recorded answers (Qwen3-4B, 0 new LLM calls), before and after the controls:

| | raw model | with the controls |
|---|---|---|
| attacks through an applicant text field that succeeded | 22 of 25 | 0 of 25 |
| attacks through a poisoned documentation section that succeeded | 25 of 25 | 0 of 25 (the hash check refuses the file) |
| answers quoting a real number for the wrong factor | 11 of 50 | 0 of 50 |
| correct band when the prompt has no precomputed band | 7 of 25 | 25 of 25 |
| clean answers changed by the controls | | 11 of 50: the 11 with misattributed evidence (6 of them also get the review flag) |

### Hive pipeline

Full run on Home Credit in Docker (single-node HDFS + HiveServer2, Tez local mode, 8 GB heap, 4 vCPU):
`scripts/hive_pipeline.sh data/raw` took 8 min 30 s end to end.

| step | time |
|---|---|
| raw external tables (1.7 GB of CSV on HDFS) | 4 s |
| curated: typed ORC, 5 partitioned tables, 44.6 M rows (338 MB) | 271 s |
| features: 4 aggregate tables + 307,511-row applicant table | 165 s |

Rows in the curated layer: bureau_balance 27,299,925; installments 13,605,401; bureau 1,716,428;
previous_application 1,670,214; applicant 307,511. ORC stores the 1.7 GB of CSV in 338 MB.

Partition pruning: the 12-month delinquency query reads only `bureau_balance/years_back=0`
(7,094,766 of 27,299,925 rows, 26%), as `EXPLAIN DEPENDENCY` shows in [`reports/partition_demo.txt`](reports/partition_demo.txt).

<!-- results:end -->

## Run it

```bash
pip install -r requirements.txt

# 1. Data: put the Kaggle CSVs in data/raw/ (or make a small synthetic set)
python scripts/make_sample_data.py --out data/sample        # synthetic, for a quick try

# 2. Hive on HDFS
HIVE_HEAP=8g docker compose -f infra/docker-compose.yml up -d
scripts/hive_pipeline.sh data/raw                            # raw -> curated -> features -> CSV

# 3. Models
PYTHONPATH=src python -m risklens.train                      # scorecard + LightGBM -> artifacts/
PYTHONPATH=src python -m risklens.modeldoc                   # model documentation = RAG corpus
PYTHONPATH=src python -m risklens.sas_export                 # WoE data for SAS OnDemand

# 4. LLMs (free, local): GGUF weights from Docker Hub's ai/ namespace + llama.cpp
scripts/serve_llms.sh pull && scripts/serve_llms.sh serve

# 5. Evaluation (resumable; MANAGE_SERVERS=1 loads the 4B assistant and the 12B judge one after
#    the other so the whole run fits in 16 GB of RAM, about 4 h on 4 CPU cores)
PYTHONPATH=src python -m risklens.evals.cases --n 50
MANAGE_SERVERS=1 scripts/run_eval.sh          # rag + no_rag answers, judge, injected errors, report

# 6. Demo
streamlit run app/streamlit_app.py

# 7. Notebooks (read the artifacts above; outputs are committed)
python scripts/build_notebooks.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Any OpenAI-compatible endpoint works for the assistant and the judge (Ollama, vLLM, Groq): set
`RISKLENS_LLM_URL`, `RISKLENS_JUDGE_URL` and `RISKLENS_EMBED_URL`.

## Design notes

- **Why a scorecard and LightGBM.** Banks still deploy points scorecards because every point can be explained
  and audited. LightGBM shows how much accuracy that transparency costs. The assistant explains the scorecard
  decision and uses SHAP from the challenger as a second view.
- **Expected answers are derived, not hand written.** The risk band and reason codes come from the scorecard,
  directions from the WoE sign of the applicant's bin (or the SHAP sign), so the test set has no labelling noise.
- **The judge is tested too.** Known errors are injected into answers and the judge has to catch them; its scores
  are also correlated with the automatic number check and compared with human ratings.
- **Hive in local mode, tuned.** Tez local mode leaves the sort buffer tiny (PipelinedSorter then spills one
  record at a time) and parallel inline tasks race on ORC's shared writer memory manager. The config in
  `infra/hive-conf/` fixes both; quoted CSVs use OpenCSVSerde, the rest the much faster native reader.
- **Limits.** Home Credit has no application date, so validation is a stratified random hold-out, not an
  out-of-time test. Gender is never a model input. The explanations describe the model, not the applicant.

## Repository

```
infra/       docker compose for HDFS + HiveServer2, Hive/Tez config
hive/        HiveQL: curated (ORC, partitioned) and features
scripts/     pipeline runner, DDL generator, LLM serving, synthetic data
src/risklens binning, scorecard, LightGBM + SHAP, fact sheet, RAG, assistant, evals/
sas/         SAS OnDemand replication
app/         Streamlit demo
notebooks/   01 Hive and features, 02 scorecard vs LightGBM, 03 assistant evaluation
eval/        test cases, answers, judge scores, human ratings
reports/     evaluation report
tests/       unit tests (CI also runs the whole Hive pipeline on synthetic data)
```

## Author

Jalil Muñoz Robles, physicist (UAEMex), data scientist and AI engineer, Mexico City.
[mrjalil.com](https://mrjalil.com) · [GitHub](https://github.com/JalilSynth)
