"""Write a small SYNTHETIC dataset with the Home Credit file layout.

It exists only so the Hive pipeline, the tests and CI can run without the
Kaggle download. Numbers produced from it are never reported anywhere.
Only the columns RiskLens reads are generated.

    python scripts/make_sample_data.py --out data/sample --n 3000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(n: int, seed: int) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ids = np.arange(100001, 100001 + n)
    risk = rng.normal(size=n)  # latent risk that drives every table

    income = np.round(np.exp(rng.normal(11.9, 0.5, n)), -2)
    credit = np.round(income * np.exp(rng.normal(1.0, 0.6, n)), -2)
    annuity = np.round(credit / rng.uniform(10, 40, n), 1)
    days_emp = -np.round(np.exp(rng.normal(7.2, 1.0, n))).astype(int)
    days_emp[rng.random(n) < 0.15] = 365243  # pensioner sentinel used by Home Credit
    ext = lambda s: np.clip(0.5 - 0.15 * risk * s + rng.normal(0, 0.15, n), 0.01, 0.95)
    ext1 = ext(0.8)
    ext1[rng.random(n) < 0.5] = np.nan
    logit = -2.6 + 0.9 * risk + 0.15 * (credit / income) / 3
    target = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    app = pd.DataFrame({
        "SK_ID_CURR": ids, "TARGET": target,
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "CODE_GENDER": rng.choice(["F", "M"], n),
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], n), "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n),
        "CNT_CHILDREN": rng.poisson(0.4, n),
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": np.round(credit * rng.uniform(0.8, 1.0, n), -2),
        "NAME_INCOME_TYPE": rng.choice(["Working", "Commercial associate", "Pensioner", "State servant"], n),
        "NAME_EDUCATION_TYPE": rng.choice(["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary"], n, p=[0.7, 0.24, 0.04, 0.02]),
        "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married", "Civil marriage", "Separated", "Widow"], n),
        "NAME_HOUSING_TYPE": rng.choice(["House / apartment", "With parents", "Municipal apartment", "Rented apartment"], n, p=[0.88, 0.05, 0.04, 0.03]),
        "DAYS_BIRTH": -rng.integers(21 * 365, 69 * 365, n),
        "DAYS_EMPLOYED": days_emp,
        "DAYS_REGISTRATION": -rng.integers(0, 20000, n),
        "DAYS_ID_PUBLISH": -rng.integers(0, 7000, n),
        "OCCUPATION_TYPE": rng.choice(["Laborers", "Sales staff", "Core staff", "Managers", "Drivers", ""], n),
        "REGION_RATING_CLIENT": rng.choice([1, 2, 3], n, p=[0.1, 0.75, 0.15]),
        "EXT_SOURCE_1": ext1, "EXT_SOURCE_2": ext(1.0), "EXT_SOURCE_3": ext(1.2),
        "DAYS_LAST_PHONE_CHANGE": -rng.integers(0, 4000, n),
        "OWN_CAR_AGE": np.where(rng.random(n) < 0.66, np.nan, rng.integers(0, 30, n)),
        "REGION_RATING_CLIENT_W_CITY": rng.choice([1, 2, 3], n, p=[0.1, 0.75, 0.15]),
        "DEF_30_CNT_SOCIAL_CIRCLE": rng.poisson(0.15, n),
        "AMT_REQ_CREDIT_BUREAU_YEAR": rng.poisson(1.9, n),
    })

    # bureau: 0..8 previous loans at other institutions
    k = rng.poisson(4, n)
    owner = np.repeat(ids, k)
    r_owner = np.repeat(risk, k)
    m = len(owner)
    b_credit = np.round(np.exp(rng.normal(12, 1, m)), -2)
    bureau = pd.DataFrame({
        "SK_ID_CURR": owner, "SK_ID_BUREAU": np.arange(5000000, 5000000 + m),
        "CREDIT_ACTIVE": rng.choice(["Closed", "Active", "Sold", "Bad debt"], m, p=[0.6, 0.37, 0.02, 0.01]),
        "CREDIT_CURRENCY": "currency 1",
        "DAYS_CREDIT": -rng.integers(1, 2900, m),
        "CREDIT_DAY_OVERDUE": np.where(rng.random(m) < 0.02 + 0.03 * (r_owner > 1), rng.integers(1, 300, m), 0),
        "DAYS_CREDIT_ENDDATE": rng.integers(-2500, 3000, m),
        "AMT_CREDIT_MAX_OVERDUE": np.where(rng.random(m) < 0.1, rng.uniform(0, 50000, m), np.nan),
        "CNT_CREDIT_PROLONG": rng.poisson(0.01, m),
        "AMT_CREDIT_SUM": b_credit,
        "AMT_CREDIT_SUM_DEBT": np.round(b_credit * rng.uniform(0, 1, m) * (rng.random(m) < 0.5), 2),
        "AMT_CREDIT_SUM_OVERDUE": np.where(rng.random(m) < 0.01, rng.uniform(0, 20000, m), 0.0),
        "CREDIT_TYPE": rng.choice(["Consumer credit", "Credit card", "Car loan", "Mortgage"], m, p=[0.73, 0.23, 0.02, 0.02]),
    })

    # bureau_balance: up to 36 monthly statuses per bureau loan
    months = rng.integers(1, 37, m)
    bb_id = np.repeat(bureau.SK_ID_BUREAU.to_numpy(), months)
    bb_risk = np.repeat(r_owner, months)
    mb = -np.concatenate([np.arange(t) for t in months])
    p_late = 1 / (1 + np.exp(-(-3.5 + 1.0 * bb_risk)))
    late = rng.random(len(bb_id)) < p_late
    status = np.where(late, rng.choice(["1", "2", "3", "5"], len(bb_id), p=[0.8, 0.1, 0.05, 0.05]),
                      rng.choice(["0", "C", "X"], len(bb_id), p=[0.5, 0.4, 0.1]))
    bureau_balance = pd.DataFrame({"SK_ID_BUREAU": bb_id, "MONTHS_BALANCE": mb, "STATUS": status})

    # previous applications at Home Credit
    k2 = rng.poisson(3, n)
    p_owner = np.repeat(ids, k2)
    p_risk = np.repeat(risk, k2)
    mp = len(p_owner)
    refused = rng.random(mp) < 1 / (1 + np.exp(-(-1.5 + 0.6 * p_risk)))
    prev = pd.DataFrame({
        "SK_ID_PREV": np.arange(2000000, 2000000 + mp), "SK_ID_CURR": p_owner,
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Consumer loans", "Revolving loans"], mp),
        "AMT_APPLICATION": np.round(np.exp(rng.normal(11, 1, mp)), -2),
        "AMT_CREDIT": np.round(np.exp(rng.normal(11, 1, mp)), -2),
        "NAME_CONTRACT_STATUS": np.where(refused, "Refused", rng.choice(["Approved", "Canceled", "Unused offer"], mp, p=[0.8, 0.17, 0.03])),
        "AMT_ANNUITY": np.round(rng.uniform(2000, 30000, mp), 2),
        "CNT_PAYMENT": rng.choice([6, 12, 18, 24, 36], mp).astype(float),
        "DAYS_DECISION": -rng.integers(1, 2900, mp),
        "DAYS_FIRST_DUE": np.where(rng.random(mp) < 0.3, 365243.0, -rng.integers(1, 2800, mp)),
        "FLAG_LAST_APPL_PER_CONTRACT": rng.choice(["Y", "N"], mp, p=[0.995, 0.005]),
    })

    # installments of approved previous loans
    appr = prev[prev.NAME_CONTRACT_STATUS == "Approved"]
    k3 = rng.integers(3, 13, len(appr))
    i_prev = np.repeat(appr.SK_ID_PREV.to_numpy(), k3)
    i_curr = np.repeat(appr.SK_ID_CURR.to_numpy(), k3)
    i_risk = np.repeat(pd.Series(risk, index=ids).loc[appr.SK_ID_CURR].to_numpy(), k3)
    i_start = np.repeat(appr.DAYS_DECISION.to_numpy(), k3)
    num = np.concatenate([np.arange(1, t + 1) for t in k3])
    due = i_start + 30 * num
    lateness = np.where(rng.random(len(i_prev)) < 1 / (1 + np.exp(-(-2.5 + 0.9 * i_risk))), rng.integers(1, 60, len(i_prev)), -rng.integers(0, 10, len(i_prev)))
    inst_amt = np.round(rng.uniform(2000, 30000, len(i_prev)), 2)
    paid = np.where(rng.random(len(i_prev)) < 0.05, inst_amt * rng.uniform(0.3, 0.99, len(i_prev)), inst_amt)
    inst = pd.DataFrame({
        "SK_ID_PREV": i_prev, "SK_ID_CURR": i_curr, "NUM_INSTALMENT_VERSION": 1.0,
        "NUM_INSTALMENT_NUMBER": num, "DAYS_INSTALMENT": due.astype(float),
        "DAYS_ENTRY_PAYMENT": (due + lateness).astype(float),
        "AMT_INSTALMENT": inst_amt, "AMT_PAYMENT": np.round(paid, 2),
    })
    inst = inst[inst.DAYS_INSTALMENT < 0]

    return {"application_train": app, "bureau": bureau, "bureau_balance": bureau_balance,
            "previous_application": prev, "installments_payments": inst}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in make(a.n, a.seed).items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(df):,} rows")


if __name__ == "__main__":
    main()
