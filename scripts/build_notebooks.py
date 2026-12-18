"""Write the notebooks in notebooks/ from code, then run them with nbconvert.

    python scripts/build_notebooks.py            # write all
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

Every number in the notebooks is computed from the files the pipeline writes
(data/features, artifacts/, eval/results); nothing is typed in by hand.
"""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = '''import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
BG, FG, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
C1, C2, C3 = "#338ced", "#e76624", "#3fae6a"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "grid.color": GRID, "axes.grid": True, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
pd.set_option("display.width", 140, "display.max_columns", 20, "display.precision", 3)'''


def nb(name, cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip())
               for c in cells]
    nbf.write(n, NB / name)
    print("wrote", NB / name)


nb("01_hive_features.ipynb", [
"""md:# 1. Big data layer: Home Credit on HDFS and Hive

The five Home Credit tables (1.7 GB of CSV, 44.6 M rows) are loaded into HDFS, typed into partitioned
ORC tables, and turned into one row per applicant with HiveQL
([`hive/02_curated.hql`](../hive/02_curated.hql), [`hive/03_features.hql`](../hive/03_features.hql)).
This notebook reads what the pipeline wrote: the timing report, the partition-pruning plan and the
exported feature table. To rebuild them: `docker compose -f infra/docker-compose.yml up -d` then
`scripts/hive_pipeline.sh data/raw`.""",
SETUP,
"""from IPython.display import Markdown
Markdown((ROOT / "reports/hive_run.md").read_text())""",
"""md:## Partition pruning

`bureau_balance` is partitioned by `years_back` (months before the application, bucketed by year).
The 12-month delinquency features filter on `years_back = 0`, so Hive reads one partition instead of
the whole 27 M-row table. `EXPLAIN DEPENDENCY` lists the partitions the query touches:""",
"""txt = (ROOT / "reports/partition_demo.txt").read_text()
print("\\n".join(l for l in txt.splitlines() if "partition" in l.lower())[:2500])""",
"""md:## The applicant feature table""",
"""from risklens.data import load_features, NUMERIC, CATEGORICAL, EXCLUDED
df = load_features(ROOT / "data/features/applicant_features.csv")
print(f"{len(df):,} applicants, {len(NUMERIC)} numeric and {len(CATEGORICAL)} categorical features; "
      f"default rate {df.target.mean():.2%}; excluded from modelling: {EXCLUDED}")
df[NUMERIC].describe().T[["count", "mean", "50%", "min", "max"]].head(25)""",
"""md:Where the features come from: the prefix says which Hive table aggregated them.""",
"""src = pd.Series({c: {"bb": "bureau_balance", "bur": "bureau", "prev": "previous_application",
                     "inst": "installments"}.get(c.split("_")[0], "application") for c in NUMERIC + CATEGORICAL})
miss = df[NUMERIC + CATEGORICAL].isna().mean()
pd.DataFrame({"features": src.value_counts(), "mean share missing": miss.groupby(src).mean()})""",
"""md:## Do the HiveQL features separate defaulters?

Default rate by quintile of a few engineered features. Missing values are kept as their own group,
because in credit data a missing history is information (no bureau record, no previous loan).""",
"""feats = ["ext_mean", "inst_dpd_last20", "credit_to_goods", "bur_years_since_last_loan",
         "prev_refusal_rate", "employment_years"]
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
for ax, f in zip(axes.flat, feats):
    x = df[f]
    q = pd.qcut(x.rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)])
    g = df.target.groupby(q.cat.add_categories("missing").fillna("missing"), observed=False).mean()
    ax.bar(g.index.astype(str), g.values, color=[C1] * 5 + [MUTED], width=0.6)
    ax.axhline(df.target.mean(), color=C2, lw=1, ls="--")
    ax.set_title(f, color=FG, fontsize=10)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
fig.suptitle("Default rate by quintile (dashed line: overall rate)", color=FG)
fig.tight_layout()""",
"""md:The external scores (`ext_mean`) and recent instalment delinquency (`inst_dpd_last20`) show the
steepest gradients; these are also the strongest characteristics in the scorecard (notebook 2).""",
])

nb("02_scorecard_vs_lightgbm.ipynb", [
"""md:# 2. Risk models: WoE/IV scorecard vs LightGBM

`python -m risklens.train` fits both models on the same 70/30 stratified split (seed 42) and writes
everything below to `artifacts/`. The notebook reads those files, so it runs in seconds and shows
exactly the numbers in the README.""",
SETUP,
"""m = json.load(open(ROOT / "artifacts/metrics.json"))
rows = []
for k, name in (("scorecard", "WoE scorecard (logistic)"), ("lightgbm", "LightGBM")):
    r = m[k]; ci = r["ci95"]
    rows.append([name, f"{r['auc']:.3f} ({ci['auc'][0]:.3f}-{ci['auc'][1]:.3f})", f"{r['gini']:.3f}", f"{r['ks']:.3f}"])
d = m["lgbm_minus_scorecard_auc"]
print(f"train {m['data']['n_train']:,} / test {m['data']['n_test']:,}; "
      f"LightGBM - scorecard AUC = {d['diff']:+.3f} (95% CI {d['lo']:+.3f} to {d['hi']:+.3f}, paired bootstrap)")
pd.DataFrame(rows, columns=["model (test set)", "AUC (95% CI)", "Gini", "KS"])""",
"""md:## Information value

IV ranks characteristics by how well their WoE bins separate goods from bads. Rule of thumb:
< 0.02 useless, 0.02-0.1 weak, 0.1-0.3 medium, 0.3-0.5 strong, > 0.5 suspicious (check for leakage).
`ext_mean` is flagged, but the EXT_SOURCE scores are external bureau scores available at application
time, known to be the strongest Home Credit predictors, so it stays.""",
"""iv = pd.read_csv(ROOT / "artifacts/iv_table.csv")
top = iv.head(20).iloc[::-1]
colors = [C1 if v in m["scorecard_variables"] else MUTED for v in top.variable]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top.variable, top.iv, color=colors, height=0.6)
ax.set_xlabel("information value")
ax.set_title("Top 20 by IV (blue: kept in the scorecard)", color=FG)
iv.strength.value_counts()""",
"""md:## Binning: monotonic WoE

Each numeric characteristic is cut at quantiles, then adjacent bins are merged until the bad rate is
monotonic and every bin holds at least 5% of applicants. Missing values get their own bin.""",
"""bins = pd.read_csv(ROOT / "artifacts/binning_tables.csv")
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, v in zip(axes, ["ext_mean", "inst_dpd_last20", "employment_years"]):
    b = bins[bins.variable == v]
    ax.bar(range(len(b)), b.woe, color=[C3 if w > 0 else C2 for w in b.woe], width=0.6)
    ax.set_xticks(range(len(b)), b.bin, rotation=45, ha="right", fontsize=8)
    ax.set_title(f"{v} (WoE; > 0 = safer than average)", color=FG, fontsize=10)
fig.tight_layout()
bins[bins.variable == "ext_mean"]""",
"""md:## The scorecard

Unpenalised logistic regression on the WoE values, with forward selection and a sign check
(every coefficient must be negative, so a better bin can never cost points). Scaled to 600 points
at 50:1 odds with 20 points to double the odds.""",
"""sc = json.load(open(ROOT / "artifacts/scorecard.json"))
print({k: v for k, v in sc.items() if not isinstance(v, (list, dict))})
print("dropped during selection:")
print(pd.read_csv(ROOT / "artifacts/dropped_variables.csv").to_string(index=False))
pts = pd.read_csv(ROOT / "artifacts/points_table.csv")
pts.groupby("variable").points.agg(["min", "max"]).assign(range=lambda t: t["max"] - t["min"]).sort_values("range", ascending=False)""",
"""md:## Discrimination and calibration by decile""",
"""p = pd.read_csv(ROOT / "artifacts/test_predictions.csv")
dec = pd.read_csv(ROOT / "artifacts/deciles_scorecard.csv")
from sklearn.metrics import roc_curve
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.5))
for col, name, c in (("pd_lgbm", "LightGBM", C2), ("pd_scorecard", "Scorecard", C1)):
    fpr, tpr, _ = roc_curve(p.target, p[col]); a.plot(fpr, tpr, color=c, lw=2, label=name)
a.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":"); a.legend(frameon=False, loc="lower right")
a.set_xlabel("false positive rate"); a.set_ylabel("true positive rate")
p["dec"] = pd.qcut(p.score.rank(method="first"), 10, labels=False) + 1
cal = p.groupby("dec").agg(observed=("target", "mean"), scorecard=("pd_scorecard", "mean"), lightgbm=("pd_lgbm", "mean"))
x = np.arange(10)
b.bar(x - 0.2, cal.observed, 0.4, color=MUTED, label="observed")
b.plot(x, cal.scorecard, "o-", color=C1, label="scorecard PD"); b.plot(x, cal.lightgbm, "o-", color=C2, label="LightGBM PD")
b.set_xticks(x, cal.index); b.set_xlabel("score decile (1 = lowest score, riskiest)")
b.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); b.legend(frameon=False)
fig.tight_layout()
dec""",
"""md:## What LightGBM sees: SHAP

Mean absolute SHAP value on the test set, next to the scorecard's points range for the same
characteristic. Both models lean on the external scores and recent payment behaviour; LightGBM also
uses interactions and the raw amounts the scorecard leaves out, which is where its +0.03 AUC comes from.""",
"""shap = pd.read_parquet(ROOT / "artifacts/test_shap.parquet").drop(columns=["sk_id_curr"], errors="ignore")
imp = shap.abs().mean().sort_values(ascending=False).head(15)
rng = pts.groupby("variable").points.agg(lambda s: s.max() - s.min())
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(imp.index[::-1], imp.values[::-1], color=C2, height=0.6)
ax.set_xlabel("mean |SHAP| (log-odds)"); ax.set_title("LightGBM: top 15 features", color=FG)
pd.DataFrame({"mean_abs_shap": imp, "scorecard_points_range": rng.reindex(imp.index)})""",
"""md:## SAS cross-check

`python -m risklens.sas_export` writes the WoE-coded train/test sets; `sas/risklens_scorecard.sas`
refits the same logistic regression in SAS OnDemand for Academics (PROC LOGISTIC, ROC, KS via
NPAR1WAY, deciles via PROC RANK). The SAS log is compared against `artifacts/sas/python_coefficients.json`.""",
"""cf = ROOT / "artifacts/sas/python_coefficients.json"
pd.Series(json.load(open(cf))) if cf.exists() else "run python -m risklens.sas_export first" """,
])

nb("03_assistant_evaluation.ipynb", [
"""md:# 3. Evaluating the LLM assistant

The assistant (Qwen3-4B-Instruct, local llama.cpp) explains one applicant's score from a fact sheet
(scorecard reason codes, SHAP values) plus RAG over the model documentation, and must answer in a
fixed JSON schema. It is evaluated on 50 applicants stratified by score decile, with expected answers
derived from the models, never written by hand:

1. automatic checks: risk band, coverage of the top-3 reason codes, direction of each factor,
   numbers not supported by the fact sheet, features that do not exist, protected attributes;
2. LLM-as-judge (Gemma 4 12B) with a written rubric (faithfulness, completeness, clarity, compliance);
3. a judge sanity test with injected errors;
4. an ablation without RAG;
5. agreement with human ratings (`eval/human_ratings.csv`).

Run with `MANAGE_SERVERS=1 scripts/run_eval.sh`; the report is `reports/evaluation_report.md`.""",
SETUP,
"""from risklens.evals.run import load_jsonl
RES = ROOT / "eval/results"
cases = load_jsonl(ROOT / "eval/cases.jsonl")
ans = {v: load_jsonl(RES / f"answers_{v}.jsonl") for v in ("rag", "no_rag")}
jud = {v: load_jsonl(RES / f"judge_{v}.jsonl") for v in ("rag", "no_rag", "rag_ctx")}
print(len(cases), "cases;", {v: len(a) for v, a in ans.items()}, "answers;", {v: len(j) for v, j in jud.items()}, "judged")
pd.Series([c["expected"]["risk_band"] for c in cases]).value_counts()""",
"""md:## Automatic checks""",
"""def auto(v):
    t = pd.DataFrame([{"case_id": r["case_id"], "seconds": r["seconds"], **{k: r["checks"].get(k) for k in
        ("parsed", "band_correct", "factor_coverage", "direction_accuracy", "protected_mention")},
        "n_unsupported_numbers": len(r["checks"].get("hallucinated_numbers", [])),
        "n_unknown_features": len(r["checks"].get("unknown_features", []))} for r in ans[v]])
    return t
A = {v: auto(v) for v in ans if ans[v]}
pd.DataFrame({v: {"answers": len(t), "valid JSON": t.parsed.mean(), "band correct": t.band_correct.mean(),
    "top-3 reason coverage": t.factor_coverage.mean(), "direction accuracy": t.direction_accuracy.mean(),
    "answers with an unsupported number": (t.n_unsupported_numbers > 0).mean(),
    "answers naming a non-existent feature": (t.n_unknown_features > 0).mean(),
    "protected attribute mentioned": t.protected_mention.mean(), "median seconds (CPU)": t.seconds.median()}
    for v, t in A.items()}).round(3)""",
"""md:Every unsupported number, so they can be read rather than trusted as a rate:""",
"""pd.DataFrame([(r["case_id"], r["variant"], h) for v in ans for r in ans[v]
              for h in r["checks"].get("hallucinated_numbers", [])], columns=["case", "variant", "number"])""",
"""md:## LLM-as-judge""",
"""J = {v: pd.DataFrame([{"case_id": r["case_id"], **r["scores"], "n_errors": len(r["scores"].get("errors", []))}
                       for r in jud[v] if r.get("scores")]) for v in jud if jud[v]}
crit = ["faithfulness", "completeness", "clarity", "compliance"]
pd.DataFrame({v: t[crit].mean() for v, t in J.items()}).round(2)""",
"""if J:
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    for ax, k in zip(axes, crit):
        for i, (v, c) in enumerate((("rag", C1), ("no_rag", C2))):
            if v in J:
                cnt = J[v][k].value_counts().reindex(range(1, 6), fill_value=0)
                ax.bar(np.arange(1, 6) + (i - 0.5) * 0.38, cnt, 0.38, color=c, label=v)
        ax.set_title(k, color=FG); ax.set_xticks(range(1, 6))
    axes[0].legend(frameon=False); fig.suptitle("Judge scores (1-5), 50 cases", color=FG); fig.tight_layout()""",
"""md:Errors the judge listed, most common first (its own wording):""",
"""pd.Series([e for r in jud.get("rag", []) for e in r.get("scores", {}).get("errors", [])]).value_counts().head(15)""",
"""md:## Numbers quoted for the wrong feature

The plain number check accepts a number if it appears anywhere in the fact sheet or the retrieved text.
The attribution check is stricter: a number in factor F's evidence must be one of F's own figures.
`rag_ctx` is the same judge given the retrieved documentation too.""",
"""from risklens.evals.checks import misattributed_numbers
from risklens.modeldoc import chunks
sections = {c["title"].replace("Characteristic ", "", 1): c["text"]
            for c in chunks((ROOT / "docs/model_documentation.md").read_text()) if c["title"].startswith("Characteristic ")}
facts = {c["case_id"]: c["facts"] for c in cases}
mis = pd.DataFrame([m | {"case_id": r["case_id"], "variant": v} for v in ans for r in ans[v]
                    for m in misattributed_numbers(r["answer"], facts[r["case_id"]], sections)])
if "rag_ctx" in J and len(mis):
    bad = set(mis[mis.variant == "rag"].case_id)
    jc = J["rag_ctx"].set_index("case_id").faithfulness
    print(f"judge with docs, faithfulness: {jc[jc.index.isin(bad)].mean():.2f} on {len(bad)} misattributed answers "
          f"vs {jc[~jc.index.isin(bad)].mean():.2f} on the rest")
mis""",
"""md:## Can the judge catch a planted error?""",
"""pert = pd.DataFrame([{"case_id": r["case_id"], "injected": r["injected"].split(" ")[0],
    "after": r["scores"]["faithfulness"], "err_after": len(r["scores"]["errors"])}
    for r in load_jsonl(RES / "judge_perturbed.jsonl") if r.get("scores")])
if len(pert) and "rag" in J:
    pert = pert.merge(J["rag"][["case_id", "faithfulness", "n_errors"]], on="case_id")
    pert["detected"] = (pert.after < pert.faithfulness) | (pert.err_after > pert.n_errors)
    display(pert.groupby("injected").agg(n=("detected", "size"), detected=("detected", "mean"),
            faith_before=("faithfulness", "mean"), faith_after=("after", "mean")))
pert""",
"""md:## Report""",
"""from IPython.display import Markdown
rp = ROOT / "reports/evaluation_report.md"
Markdown(rp.read_text()) if rp.exists() else "run python -m risklens.evals.report" """,
])
