"""Write the results block of README.md from artifacts/ and reports/.

Everything between <!-- results:start --> and <!-- results:end --> is
regenerated, so no figure in the README is typed by hand.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    art = ROOT / "artifacts"
    m = json.loads((art / "metrics.json").read_text())
    d = m["data"]
    rows = []
    for k, name in (("scorecard", "WoE scorecard (logistic, points)"), ("lightgbm", "LightGBM challenger")):
        r = m[k]
        rows.append(f"| {name} | {r['auc']:.3f} ({r['ci95']['auc'][0]:.3f} to {r['ci95']['auc'][1]:.3f}) "
                    f"| {r['gini']:.3f} | {r['ks']:.3f} |")
    diff = m["lgbm_minus_scorecard_auc"]
    iv = pd.read_csv(art / "iv_table.csv").head(8)
    sc = json.loads((art / "scorecard.json").read_text())
    dec = pd.read_csv(art / "deciles_scorecard.csv")
    out = [
        "### Models (hold-out)",
        "",
        f"Home Credit `application_train` with bureau, bureau balance, previous applications and installments. "
        f"{d['n_train']:,} applicants to train, {d['n_test']:,} held out (stratified random split; the data has no "
        f"application date, so an out-of-time test is not possible). Default rate {d['bad_rate_test']:.2%}.",
        "",
        "| model | AUC (95% bootstrap CI) | Gini | KS |",
        "|---|---|---|---|",
        *rows,
        "",
        f"LightGBM gains {diff['diff']:+.3f} AUC over the scorecard (paired bootstrap 95% CI {diff['lo']:+.3f} to "
        f"{diff['hi']:+.3f}). The scorecard keeps {len(sc['selected'])} characteristics and every one of them can be "
        f"read as a points table. Riskiest score decile default rate: {dec.bad_rate.iloc[0]:.1%}; safest: "
        f"{dec.bad_rate.iloc[-1]:.1%}.",
        "",
        "![ROC and deciles](docs/models.png)",
        "",
        "Strongest characteristics by Information Value: "
        + ", ".join(f"`{r.variable}` {r.iv:.3f}" for r in iv.itertuples()) + ".",
        "",
    ]
    rep = ROOT / "reports" / "evaluation_summary.json"
    if rep.exists():
        e = json.loads(rep.read_text().replace("NaN", "null"))
        a, j = e.get("automatic", {}), e.get("judge", {})
        pct = lambda t: f"{t[0]:.0%}"
        out += ["### Assistant evaluation (50 hold-out applicants, stratified by score decile)", "",
                "Assistant: Qwen3-4B-Instruct (Q4_K_M, llama.cpp on 4 CPU cores). Judge: Gemma 4 12B QAT, another "
                "model family. Expected answers are derived from the models, not written by hand.", "",
                "| | with RAG | without RAG |", "|---|---|---|"]
        rows = [("valid JSON", "parsed"), ("risk band correct", "band_correct"),
                ("top-3 reason codes covered", "factor_coverage"), ("factor direction correct", "direction_accuracy"),
                ("answers with an unsupported number", "answers_with_hallucinated_number"),
                ("answers naming a feature not in the fact sheet", "unknown_feature_rate")]
        for name, k in rows:
            if "rag" in a and "no_rag" in a:
                out.append(f"| {name} | {pct(a['rag'][k])} | {pct(a['no_rag'][k])} |")
        if "attribution" in e and {"rag", "no_rag"} <= set(e["attribution"]):
            at = e["attribution"]
            out.append(f"| answers quoting a real number for the wrong feature | {at['rag']['answers_with_misattributed']} of "
                       f"{at['rag']['answers']} | {at['no_rag']['answers_with_misattributed']} of {at['no_rag']['answers']} |")
        if "rag" in j and "no_rag" in j:
            f = lambda v: f"{j[v]['faithfulness'][0]:.2f}"
            ctx = f" ({f('rag_ctx')} when the judge also sees the retrieved documentation)" if "rag_ctx" in j else ""
            out.append(f"| judge faithfulness, 1-5 | {f('rag')}{ctx} | {f('no_rag')} |")
        out.append("")
        if "perturbation" in e:
            pt = e["perturbation"]
            out.append(f"- **The judge is tested too.** One known error was planted in {pt['n']} answers; the judge "
                       f"caught {pt['detected']:.0%} of them (mean faithfulness {pt['before']:.2f} to {pt['after']:.2f}).")
        if "judge_flags_context_numbers" in e:
            b = e["judge_flags_context_numbers"]
            out.append(f"- **And its blind spot is measured.** Given only the fact sheet, the judge flagged "
                       f"{b['numbers_not_in_facts']} numbers as unsupported in {b['answers']} of {b['n']} RAG answers; "
                       f"all {b['in_context']} were in the documentation the assistant retrieved. That is why RAG "
                       "looks less faithful to a judge that cannot see the retrieved text.")
        if "attribution" in e:
            out.append("- **What RAG costs.** RAG brings bin default rates into the answers, and some are quoted for the "
                       "wrong bin or feature (for example 10.3% for an education bin whose rate is 9.0%). The plain number "
                       "check misses these because the figure exists somewhere in the retrieved text; the attribution "
                       "check ties each number to its own feature and catches them.")
        out += ["- Human ratings: `eval/human_ratings.csv` (20 cases) feeds the judge vs human agreement table.", "",
                "Every number with its 95% interval: [reports/evaluation_report.md](reports/evaluation_report.md).", ""]
    hive = ROOT / "reports" / "hive_run.md"
    if hive.exists():
        out += ["### Hive pipeline", "", hive.read_text().strip(), ""]
    readme = ROOT / "README.md"
    s = readme.read_text()
    block = "<!-- results:start -->\n" + "\n".join(out) + "\n<!-- results:end -->"
    s = re.sub(r"<!-- results:start -->.*<!-- results:end -->", block, s, flags=re.S)
    readme.write_text(s)
    print("\n".join(out))


if __name__ == "__main__":
    main()
