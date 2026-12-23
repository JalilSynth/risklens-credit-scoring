"""RiskLens demo: score, explanation and evaluation panel.

    streamlit run app/streamlit_app.py

Reads `artifacts/` when a full training run exists, otherwise the small
`demo/` bundle committed to the repo. Live explanations need an
OpenAI-compatible LLM (RISKLENS_LLM_URL); without one the app shows the
answers recorded during the evaluation run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risklens.evals.judge import CRITERIA  # noqa: E402
from risklens.service import RiskLens  # noqa: E402

RAISE, LOWER, NEUTRAL = "#e76624", "#338ced", "#9c9c9c"
BASE = ROOT / "artifacts" if (ROOT / "artifacts" / "models.joblib").exists() else ROOT / "demo"

st.set_page_config(page_title="RiskLens", layout="wide")


@st.cache_resource
def load() -> RiskLens:
    doc = BASE / "model_documentation.md"
    return RiskLens(BASE, doc if doc.exists() else ROOT / "docs" / "model_documentation.md")


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


rl = load()
cases = {c["applicant_id"]: c for c in jsonl(ROOT / "eval" / "cases.jsonl")}
answers = {r["case_id"]: r for r in jsonl(ROOT / "eval" / "results" / "answers_rag.jsonl")}
judged = {r["case_id"]: r for r in jsonl(ROOT / "eval" / "results" / "judge_rag.jsonl")}

st.title("RiskLens")
st.caption("Credit scoring on Hadoop/Hive, a WoE scorecard vs. LightGBM, and an LLM explainer "
           "that is evaluated before anyone trusts it. Data: Home Credit Default Risk (public).")

tab_app, tab_model, tab_eval, tab_rate = st.tabs(["Applicant", "Model", "Evaluation", "Rate answers"])

with tab_app:
    ids = list(cases) + [i for i in rl.preds.index[:300] if i not in cases]
    aid = st.selectbox("Hold-out applicant", ids, format_func=lambda i: f"{i}" + ("  (evaluated case)" if i in cases else ""))
    f = rl.facts(int(aid))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score", f["score"])
    c2.metric("Risk band", f["risk_band"])
    c3.metric("PD scorecard", f"{f['pd_scorecard']:.1%}")
    c4.metric("PD LightGBM", f"{f['pd_lightgbm']:.1%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Scorecard reason codes")
        rc = pd.DataFrame(f["scorecard_reason_codes"])[["feature", "applicant_value", "bin", "points", "max_points", "points_lost"]]
        st.dataframe(rc, hide_index=True, width="stretch")
    with right:
        st.subheader("SHAP (LightGBM challenger)")
        sh = pd.DataFrame(f["shap_raises_risk"] + f["shap_lowers_risk"])
        if len(sh):
            sh["effect"] = sh.shap_logodds.map(lambda v: "raises risk" if v > 0 else "lowers risk")
            chart = alt.Chart(sh).mark_bar(cornerRadiusEnd=4, size=16).encode(
                x=alt.X("shap_logodds:Q", title="SHAP, log-odds of default"),
                y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.Color("effect:N", scale=alt.Scale(domain=["raises risk", "lowers risk"], range=[RAISE, LOWER]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["feature", "description", "applicant_value", "shap_logodds"],
            ).properties(height=alt.Step(28))
            st.altair_chart(chart, width="stretch")

    st.subheader("Explanation")
    live = st.toggle("Ask the LLM live (needs RISKLENS_LLM_URL)", value=False)
    if live:
        from risklens.assistant import explain_guarded
        from risklens.llm import LLM
        from risklens.rag import Retriever
        with st.spinner("Generating..."):
            try:
                res = explain_guarded(f, LLM(), Retriever(rl.doc_chunks),
                                      categories=rl.categories, sections=rl.doc_sections)
                st.session_state["live"] = res
            except Exception as e:  # noqa: BLE001
                st.error(f"Live answer failed: {e}")
        res = st.session_state.get("live")
    else:
        case = cases.get(int(aid))
        res = answers.get(case["case_id"]) if case else None
        if res is None:
            st.info("No recorded answer for this applicant. Pick an evaluated case or turn on live mode.")
    if res and res.get("answer"):
        a = res["answer"]
        st.markdown(f"**{a['summary']}**")
        st.write(a["explanation"])
        st.dataframe(pd.DataFrame(a["factors"]), hide_index=True, width="stretch")
        st.caption(f"Model `{res['model']}` · {res['seconds']} s · retrieved: {', '.join(res.get('context_titles', []))}")
        if res.get("guard_issues"):
            st.warning("Runtime controls changed this answer: " + "; ".join(res["guard_issues"]))
        if "checks" in res:
            ch = res["checks"]
            st.caption(f"Automatic checks: band correct {ch['band_correct']}, reason-code coverage "
                       f"{ch['factor_coverage']:.0%}, unsupported numbers {ch['hallucinated_numbers'] or 'none'}")
        case = cases.get(int(aid))
        if case and case["case_id"] in judged and judged[case["case_id"]]["scores"]:
            st.caption("Judge: " + ", ".join(f"{k} {judged[case['case_id']]['scores'][k]}/5" for k in CRITERIA))

with tab_model:
    m = rl.metrics
    st.subheader("Hold-out performance")
    perf = pd.DataFrame([{"model": k, "AUC": m[k]["auc"], "Gini": m[k]["gini"], "KS": m[k]["ks"],
                          "AUC 95% CI": f"{m[k]['ci95']['auc'][0]:.3f} to {m[k]['ci95']['auc'][1]:.3f}"}
                         for k in ("scorecard", "lightgbm")])
    st.dataframe(perf.round(3), hide_index=True)
    d = m["lgbm_minus_scorecard_auc"]
    st.caption(f"LightGBM minus scorecard AUC: {d['diff']:.3f} (paired bootstrap 95% CI {d['lo']:.3f} to {d['hi']:.3f}). "
               f"Train {m['data']['n_train']:,} / hold-out {m['data']['n_test']:,} applicants.")
    a, b = st.columns(2)
    with a:
        st.subheader("Default rate by score decile")
        dec = pd.read_csv(BASE / "deciles_scorecard.csv")
        st.altair_chart(alt.Chart(dec).mark_bar(cornerRadiusEnd=4, color=LOWER, size=22).encode(
            x=alt.X("decile:O", title="decile (1 = riskiest)", axis=alt.Axis(labelAngle=0)), y=alt.Y("bad_rate:Q", title="default rate", axis=alt.Axis(format="%")),
            tooltip=["decile", "n", alt.Tooltip("bad_rate:Q", format=".1%"), "min_score", "max_score"]).properties(height=260),
            width="stretch")
    with b:
        st.subheader("Information value, top 15")
        iv = pd.read_csv(BASE / "iv_table.csv").head(15)
        st.altair_chart(alt.Chart(iv).mark_bar(cornerRadiusEnd=4, color=LOWER, size=12).encode(
            x=alt.X("iv:Q", title="IV"), y=alt.Y("variable:N", sort="-x", title=None),
            tooltip=["variable", alt.Tooltip("iv:Q", format=".3f"), "strength", "n_bins"]).properties(height=alt.Step(20)),
            width="stretch")
    st.subheader("Scorecard points")
    st.dataframe(pd.read_csv(BASE / "points_table.csv").round(3), hide_index=True, width="stretch", height=300)

with tab_eval:
    rep = ROOT / "reports" / "evaluation_report.md"
    st.markdown(rep.read_text() if rep.exists() else "Run `python -m risklens.evals.report` first.")

with tab_rate:
    st.write("Score answers with the same rubric as the judge, without seeing its scores. "
             "Saved to `eval/human_ratings.csv`.")
    hp = ROOT / "eval" / "human_ratings.csv"
    if not hp.exists():
        st.info("Create the sheet with `python -m risklens.evals.human` first.")
    else:
        h = pd.read_csv(hp)
        cid = st.selectbox("Case", h.case_id.tolist())
        r = answers.get(cid)
        c = next((c for c in cases.values() if c["case_id"] == cid), None)
        if r and c:
            l, rgt = st.columns(2)
            l.json(c["facts"], expanded=False)
            rgt.json(r["answer"])
            row = h.index[h.case_id == cid][0]
            vals = {}
            cols = st.columns(4)
            for col, k in zip(cols, CRITERIA):
                cur = h.at[row, k]
                vals[k] = col.select_slider(k, options=[1, 2, 3, 4, 5], value=int(cur) if pd.notna(cur) else 3, key=f"{cid}{k}")
            note = st.text_input("notes", value="" if pd.isna(h.at[row, "notes"]) else str(h.at[row, "notes"]))
            if st.button("Save rating"):
                for k, v in vals.items():
                    h.at[row, k] = v
                h.at[row, "notes"] = note
                h.to_csv(hp, index=False)
                st.success("Saved")
