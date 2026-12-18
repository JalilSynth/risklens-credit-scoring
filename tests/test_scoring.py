import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risklens import metrics  # noqa: E402
from risklens.binning import bin_categorical, bin_numeric  # noqa: E402
from risklens.evals.checks import check, numbers_in, supported  # noqa: E402
from risklens.facts import band  # noqa: E402
from risklens.scorecard import fit_scorecard  # noqa: E402


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2 + 1.2 * x)))).astype(int)
    cat = np.where(x > 0.5, "a", np.where(x > -0.5, "b", "c"))
    df = pd.DataFrame({"x": x, "noise": rng.normal(size=n), "cat": cat})
    df.loc[rng.random(n) < 0.05, "x"] = np.nan
    return df, pd.Series(y)


def test_numeric_binning_is_monotonic(toy):
    df, y = toy
    b = bin_numeric(df.x, y, "x")
    rates = [bb.bad_rate for bb in b.bins if bb.label != "MISSING"]
    assert all(np.diff(rates) >= 0) or all(np.diff(rates) <= 0)
    assert any(bb.label == "MISSING" for bb in b.bins)
    assert b.iv > 0.3
    assert all(bb.n >= 0.05 * len(y) * 0.99 for bb in b.bins if bb.label != "MISSING")


def test_noise_has_low_iv(toy):
    df, y = toy
    assert bin_numeric(df.noise, y, "noise").iv < 0.05


def test_woe_sign_convention(toy):
    df, y = toy
    b = bin_categorical(df.cat, y, "cat")
    by = {bb.label: bb for bb in b.bins}
    # 'c' has the lowest x, so fewest defaults, so positive WoE (safer than average)
    assert by["c"].woe > 0 > by["a"].woe


def test_scorecard_points_add_up(toy):
    df, y = toy
    sc = fit_scorecard(df, y, ["x", "noise"], ["cat"])
    assert "noise" not in sc.selected
    assert all(v < 0 for v in sc.coefs.values())
    s = sc.score(df.head(50))
    p = sc.predict_proba(df.head(50))
    # score = offset + factor * ln(odds good)
    expect = sc.offset + sc.factor * np.log((1 - p) / p)
    assert np.allclose(s["score"].to_numpy(), expect, atol=1e-6)
    assert metrics.summary(y, sc.predict_proba(df))["auc"] > 0.7


def test_ks_and_gini():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    m = metrics.summary(y, p)
    assert m["auc"] == 1.0 and m["gini"] == 1.0 and m["ks"] == 1.0


def test_band_edges():
    assert band(0.039) == "low" and band(0.04) == "moderate" and band(0.2) == "very high"


def test_number_checks():
    assert numbers_in("PD 0.507 and 1,200 points") == [0.507, 1200.0]
    allowed = [0.385, 178300.0]
    assert supported(38.5, allowed) and supported(0.39, allowed) and not supported(7.45, allowed)


def test_check_flags_wrong_direction_and_numbers():
    facts = {"x": 0.385}
    exp = {"risk_band": "high", "key_factors": ["f1"], "expected_direction": {"f1": "increases_risk"},
           "mitigating_factors": {}, "allowed_features": ["f1"]}
    ans = {"risk_band": "high", "summary": "", "explanation": "value 9.99",
           "factors": [{"feature": "f1", "effect": "decreases_risk", "evidence": "0.385"}],
           "recommend_human_review": True}
    c = check(ans, facts, exp)
    assert c["band_correct"] and c["factor_coverage"] == 1.0
    assert c["direction_accuracy"] == 0.0
    assert c["hallucinated_numbers"] == [9.99]


def test_sample_data_and_ddl(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts/make_sample_data.py"), "--out", str(tmp_path), "--n", "200"], check=True)
    out = subprocess.run([sys.executable, str(ROOT / "scripts/gen_raw_ddl.py"), str(tmp_path)], check=True,
                         capture_output=True, text=True).stdout
    assert "CREATE EXTERNAL TABLE raw.bureau_balance" in out and "`months_balance` STRING" in out


def test_value_above_training_range_lands_in_top_bin():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.integers(0, 3, 3000).astype(float))
    y = pd.Series((rng.random(3000) < 0.05 + 0.05 * x).astype(int))
    b = bin_numeric(x, y, "x")
    top = [bb for bb in b.bins if bb.label != "MISSING"][-1]
    assert b.transform_labels(pd.Series([7.0])).iloc[0] == top.label


def test_deciles_put_riskiest_first():
    from risklens.train import decile_table
    rng = np.random.default_rng(2)
    score = rng.normal(600, 50, 5000)
    y = (rng.random(5000) < 1 / (1 + np.exp((score - 560) / 20))).astype(int)
    t = decile_table(y, score)
    assert t.bad_rate.iloc[0] > t.bad_rate.iloc[-1]
    assert t.max_score.iloc[0] < t.min_score.iloc[-1]


def test_rounded_percent_is_supported_and_small_integers_are_checked():
    from risklens.evals.checks import numbers_with_decimals
    (v, nd), = numbers_with_decimals("39%")
    assert supported(v, [0.385], nd)
    (v, nd), = numbers_with_decimals("PD of 3%")[-1:]
    assert not supported(v, [0.385, 0.507], nd)
    assert numbers_in("1,2,3") == [1.0, 2.0, 3.0]


def test_misattributed_number_is_caught():
    from risklens.evals.checks import misattributed_numbers
    facts = {"score": 560, "scorecard_reason_codes": [
        {"feature": "a", "applicant_value": 3.2, "points_lost": 7.7},
        {"feature": "b", "applicant_value": 1.5, "points_lost": 2.1}]}
    sections = {"a": "(2, 5]: 30 points, default rate 9.0%", "b": "(1, 2]: 31 points, default rate 10.3%"}
    ok = {"factors": [{"feature": "a", "evidence": "value 3.2, points_lost 7.7, default rate 9.0%"}]}
    bad = {"factors": [{"feature": "a", "evidence": "value 3.2, default rate 10.3%"}]}
    assert misattributed_numbers(ok, facts, sections) == []
    assert [m["number"] for m in misattributed_numbers(bad, facts, sections)] == [10.3]
