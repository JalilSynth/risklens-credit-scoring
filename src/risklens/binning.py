"""Monotonic binning, Weight of Evidence and Information Value.

Convention (the usual one in banking): target = 1 is a default ("bad").
WoE = ln(share of goods / share of bads), so a positive WoE means the bin is
safer than average. IV = sum((share goods - share bads) * WoE).

Numeric variables start from quantile bins and adjacent bins are merged until
the bad rate is monotonic and every bin holds at least `min_bin_share` of the
population. Missing values always get their own bin. Categorical variables
group rare levels into OTHER and merge levels with similar bad rates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = "MISSING"
OTHER = "OTHER"
EPS = 0.5  # additive smoothing for empty cells


@dataclass
class Bin:
    label: str
    lower: float | None = None   # numeric bins: (lower, upper]
    upper: float | None = None
    levels: list[str] = field(default_factory=list)  # categorical bins
    n: int = 0
    bads: int = 0
    woe: float = 0.0

    @property
    def bad_rate(self) -> float:
        return self.bads / self.n if self.n else float("nan")


@dataclass
class VarBinning:
    name: str
    kind: str  # "numeric" | "categorical"
    bins: list[Bin]
    iv: float = 0.0

    def transform_labels(self, x: pd.Series) -> pd.Series:
        if self.kind == "numeric":
            v = pd.to_numeric(x, errors="coerce")
            out = pd.Series(MISSING, index=x.index, dtype=object)
            num_bins = [b for b in self.bins if b.label != MISSING]
            for b in num_bins:
                lo = -np.inf if b.lower is None else b.lower
                hi = np.inf if b.upper is None else b.upper
                out[(v > lo) & (v <= hi)] = b.label
            return out
        lookup = {lvl: b.label for b in self.bins for lvl in b.levels}
        other = next((b.label for b in self.bins if OTHER in b.levels), None)
        s = x.astype(object).where(x.notna(), MISSING).astype(str)
        mapped = s.map(lookup)
        fallback = other if other is not None else max(self.bins, key=lambda b: b.n).label
        return mapped.fillna(fallback)

    def transform_woe(self, x: pd.Series) -> pd.Series:
        woe = {b.label: b.woe for b in self.bins}
        labels = self.transform_labels(x)
        # an unseen missing bin gets WoE 0 (population average)
        return labels.map(woe).fillna(0.0).astype(float)

    def table(self) -> pd.DataFrame:
        tot_b = sum(b.bads for b in self.bins)
        tot_g = sum(b.n - b.bads for b in self.bins)
        rows = []
        for b in self.bins:
            g = b.n - b.bads
            rows.append({
                "variable": self.name, "bin": b.label, "n": b.n,
                "share": b.n / max(1, sum(x.n for x in self.bins)),
                "bad_rate": b.bad_rate, "woe": b.woe,
                "iv_part": (g / tot_g - b.bads / tot_b) * b.woe if tot_b and tot_g else 0.0,
            })
        return pd.DataFrame(rows)


def _woe(n: int, bads: int, tot_g: int, tot_b: int) -> float:
    g = n - bads
    return float(np.log(((g + EPS) / (tot_g + EPS)) / ((bads + EPS) / (tot_b + EPS))))


def _finish(name: str, kind: str, bins: list[Bin], tot_g: int, tot_b: int) -> VarBinning:
    iv = 0.0
    for b in bins:
        b.woe = _woe(b.n, b.bads, tot_g, tot_b)
        iv += ((b.n - b.bads) / tot_g - b.bads / tot_b) * b.woe
    return VarBinning(name, kind, bins, iv)


def _fmt(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "inf"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.3g}"


def bin_numeric(x: pd.Series, y: pd.Series, name: str, max_bins: int = 20,
                min_bin_share: float = 0.05) -> VarBinning:
    v = pd.to_numeric(x, errors="coerce")
    y = y.astype(int)
    tot_b = int(y.sum())
    tot_g = int(len(y) - tot_b)
    miss = v.isna()
    vv, yy = v[~miss], y[~miss]

    edges = np.unique(np.quantile(vv, np.linspace(0, 1, max_bins + 1)[1:-1])) if len(vv) else np.array([])
    # groups as [upper_edge, n, bads]
    cuts = list(edges) + [np.inf]
    idx = np.searchsorted(np.array(cuts), vv.to_numpy(), side="left")
    groups = []
    for i, up in enumerate(cuts):
        m = idx == i
        if m.sum() == 0:
            continue
        groups.append([up, int(m.sum()), int(yy.to_numpy()[m].sum())])

    def rate(g):
        return g[2] / g[1]

    # direction of the overall trend decides which monotonic shape we enforce
    if len(groups) > 1:
        r = np.array([rate(g) for g in groups])
        c = np.corrcoef(np.arange(len(r)), r)[0, 1] if r.std() > 0 else 1.0
        direction = 1.0 if (not np.isfinite(c) or c == 0) else float(np.sign(c))
    else:
        direction = 1.0

    def merge(i):  # merge group i with i+1
        groups[i + 1][1] += groups[i][1]
        groups[i + 1][2] += groups[i][2]
        del groups[i]

    changed = True
    while changed and len(groups) > 1:
        changed = False
        for i in range(len(groups) - 1):
            if direction * (rate(groups[i + 1]) - rate(groups[i])) < 0:
                merge(i)
                changed = True
                break
    min_n = min_bin_share * len(y)
    while len(groups) > 1:
        small = [i for i, g in enumerate(groups) if g[1] < min_n]
        if not small:
            break
        i = small[0]
        if i == len(groups) - 1:
            i -= 1
        merge(i)

    bins: list[Bin] = []
    lower = None
    for up, n, b in groups:
        upper = None if not np.isfinite(up) else float(up)
        if lower is None and upper is None:
            label = "all"
        elif lower is None:
            label = f"<= {_fmt(upper)}"
        elif upper is None:
            label = f"> {_fmt(lower)}"
        else:
            label = f"({_fmt(lower)}, {_fmt(upper)}]"
        bins.append(Bin(label=label, lower=lower, upper=upper, n=n, bads=b))
        lower = upper
    # the top bin is open-ended, so values above the training maximum land in it
    if bins and bins[-1].upper is not None:
        last = bins[-1]
        last.upper = None
        last.label = "all" if last.lower is None else f"> {_fmt(last.lower)}"
    if miss.any():
        bins.append(Bin(label=MISSING, n=int(miss.sum()), bads=int(y[miss].sum())))
    return _finish(name, "numeric", bins, tot_g, tot_b)


def bin_categorical(x: pd.Series, y: pd.Series, name: str, rare_share: float = 0.01,
                    min_bin_share: float = 0.05, max_bins: int = 8) -> VarBinning:
    s = x.astype(object).where(x.notna(), MISSING).astype(str)
    y = y.astype(int)
    tot_b = int(y.sum())
    tot_g = int(len(y) - tot_b)
    counts = s.value_counts()
    rare = counts[counts < rare_share * len(s)].index
    s = s.where(~s.isin(rare), OTHER)
    stats = pd.DataFrame({"s": s, "y": y}).groupby("s")["y"].agg(["count", "sum"])
    stats["rate"] = stats["sum"] / stats["count"]
    stats = stats.sort_values("rate")
    groups = [[[lvl], int(r["count"]), int(r["sum"])] for lvl, r in stats.iterrows()]
    min_n = min_bin_share * len(y)

    def merge_closest():
        rates = [g[2] / g[1] for g in groups]
        gaps = [rates[i + 1] - rates[i] for i in range(len(groups) - 1)]
        i = int(np.argmin(gaps))
        groups[i] = [groups[i][0] + groups[i + 1][0], groups[i][1] + groups[i + 1][1], groups[i][2] + groups[i + 1][2]]
        del groups[i + 1]

    while len(groups) > 1 and (len(groups) > max_bins or min(g[1] for g in groups) < min_n):
        smalls = [i for i, g in enumerate(groups) if g[1] < min_n]
        if smalls and len(groups) <= max_bins:
            i = smalls[0]
            j = i + 1 if i + 1 < len(groups) else i - 1
            a, b = sorted((i, j))
            groups[a] = [groups[a][0] + groups[b][0], groups[a][1] + groups[b][1], groups[a][2] + groups[b][2]]
            del groups[b]
        else:
            merge_closest()
    bins = [Bin(label=" | ".join(sorted(g[0])), levels=g[0], n=g[1], bads=g[2]) for g in groups]
    if len(rare) and not any(OTHER in b.levels for b in bins):
        pass
    return _finish(name, "categorical", bins, tot_g, tot_b)


def fit_binnings(df: pd.DataFrame, y: pd.Series, numeric: list[str], categorical: list[str]) -> dict[str, VarBinning]:
    out = {}
    for c in numeric:
        out[c] = bin_numeric(df[c], y, c)
    for c in categorical:
        out[c] = bin_categorical(df[c], y, c)
    return out


def iv_table(binnings: dict[str, VarBinning]) -> pd.DataFrame:
    t = pd.DataFrame({"variable": list(binnings), "iv": [b.iv for b in binnings.values()],
                      "n_bins": [len(b.bins) for b in binnings.values()]})
    def strength(iv):
        if iv < 0.02:
            return "useless"
        if iv < 0.1:
            return "weak"
        if iv < 0.3:
            return "medium"
        if iv < 0.5:
            return "strong"
        return "suspicious"
    t["strength"] = t["iv"].map(strength)
    return t.sort_values("iv", ascending=False).reset_index(drop=True)
