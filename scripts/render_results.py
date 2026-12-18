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
        out += ["### Assistant evaluation", "",
                "See [reports/evaluation_report.md](reports/evaluation_report.md) for every metric with its interval.", ""]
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
