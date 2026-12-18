"""ROC curves and default rate by score decile: docs/models.png."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
BG, FG, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
C1, C2 = "#338ced", "#e76624"

p = pd.read_csv(ROOT / "artifacts/test_predictions.csv")
dec = pd.read_csv(ROOT / "artifacts/deciles_scorecard.csv")
plt.rcParams.update({"text.color": FG, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "font.size": 11})
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=BG)
for ax in (a, b):
    ax.set_facecolor(BG)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
for k, (col, name, c) in enumerate((("pd_lgbm", "LightGBM", C2), ("pd_scorecard", "Scorecard", C1))):
    fpr, tpr, _ = roc_curve(p.target, p[col])
    auc = roc_auc_score(p.target, p[col])
    a.plot(fpr, tpr, color=c, linewidth=2)
    y0 = 0.22 - 0.09 * k  # key in the empty lower-right corner
    a.plot([0.52, 0.60], [y0, y0], color=c, linewidth=3)
    a.text(0.63, y0, f"{name}  AUC {auc:.3f}", color=FG, va="center")
a.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
a.set_xlabel("false positive rate")
a.set_ylabel("true positive rate")
a.set_title("Hold-out ROC (92,254 applicants)", color=FG, loc="left")
b.bar(dec.decile, dec.bad_rate, color=C1, width=0.7)
for x, y in zip(dec.decile, dec.bad_rate):
    if x in (1, 10):
        b.text(x, y + 0.004, f"{y:.1%}", ha="center", color=FG)
b.set_xticks(dec.decile)
b.set_xlabel("scorecard decile (1 = lowest score)")
b.set_ylabel("default rate")
b.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
b.set_title("Default rate by score decile", color=FG, loc="left")
fig.tight_layout()
fig.savefig(ROOT / "docs/models.png", dpi=160, facecolor=BG)
print("wrote docs/models.png")
