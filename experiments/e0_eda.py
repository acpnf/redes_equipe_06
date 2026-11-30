"""E0 — Análise exploratória: taxa de churn por variável categórica e distribuição das numéricas."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from data import load_clean, CATEGORICAL
from exp_utils import save_json
INK2, GRID = "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
df = load_clean(); base = df.Churn.mean()
# associação de cada categórica com o alvo: V de Cramér
from scipy.stats import chi2_contingency
cv = {}
for c in CATEGORICAL:
    t = pd.crosstab(df[c], df.Churn); chi2 = chi2_contingency(t)[0]
    cv[c] = float(np.sqrt(chi2 / (len(df) * (min(t.shape) - 1))))
top = sorted(cv, key=cv.get, reverse=True)[:6]
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
for a, c in zip(axes.ravel(), top):
    r = df.groupby(c).Churn.agg(["mean", "size"]).sort_values("mean")
    a.barh(range(len(r)), r["mean"], color="#2a78d6", height=0.6, edgecolor="white", lw=2)
    a.axvline(base, color=INK2, ls="--", lw=1)
    for i, (m, n) in enumerate(zip(r["mean"], r["size"])):
        a.text(m + 0.01, i, f"{m:.0%} (n={n})", va="center", fontsize=8)
    a.set_yticks(range(len(r)), r.index, fontsize=8); a.set_xlim(0, 0.7)
    a.set_title(f"{c}  (V de Cramér = {cv[c]:.2f})", fontsize=10)
fig.suptitle(f"Taxa de churn por categoria — 6 variáveis mais associadas (linha tracejada: média {base:.1%})", y=1.01)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "eda_categorical.png"); plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for a, c in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
    bins = np.linspace(df[c].min(), df[c].max(), 30)
    a.hist(df[df.Churn == 0][c], bins=bins, color="#2a78d6", alpha=0.6, density=True, label="Não churn")
    a.hist(df[df.Churn == 1][c], bins=bins, color="#eb6834", alpha=0.6, density=True, label="Churn")
    a.set_title(c); a.set_yticks([])
axes[0].legend()
fig.suptitle("Distribuição das variáveis numéricas por classe (densidade)", y=1.03)
fig.savefig(ROOT / "figures" / "eda_numeric.png"); plt.close(fig)
save_json({"cramers_v": cv, "churn_rate": base, "n": len(df),
           "by_contract": df.groupby("Contract").Churn.mean().to_dict()}, "e0_eda.json")
print(sorted(cv.items(), key=lambda x: -x[1])[:8])
