"""
E5 — Análise estatística e figuras.

Testes:
  * Friedman (k modelos x N=10 partições) sobre KS de teste + pós-teste de Nemenyi
    (diferença crítica, Demšar 2006).
  * t pareado CORRIGIDO para reamostragem repetida (Nadeau & Bengio, 2003): as 10 partições
    compartilham exemplos, então a variância ingênua é subestimada; corrige-se por
    (1/J + n_teste/n_treino). Holm para comparações múltiplas contra o melhor modelo.
  * Na partição 0: IC 95% por bootstrap estratificado (B=2000) para KS e AUROC e teste de
    DeLong (AUROC pareada) de cada modelo contra o melhor.
Métricas por conjunto: módulo comum metricas.py (via src/metrics.py). Se o E4 tiver gerado as
colunas testvt_* (limiar escolhido na validação), a tabela também traz F1/recall/precisão nesse
limiar (colunas *_vt_mean).
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from exp_utils import RESULTS, load_json, save_json
from metrics import ks_statistic, ks_curves, bootstrap_ci, delong_test, verify_ks

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
NAMES = {"mlp": "MLP (Optuna)", "mlp_base": "MLP base 1×10", "gb": "Gradient Boosting", "xgb": "XGBoost", "stab": "STab", "kan": "KAN",
         "tabkan": "TabKAN", "tabpfn": "TabPFN v2", "mitra": "Mitra"}
# paleta categórica validada (ordem fixa por entidade, nunca por ranking)
COLORS = {"mlp": "#2a78d6", "mlp_base": "#6250d6", "gb": "#eb6834", "xgb": "#1baf7a", "stab": "#eda100", "kan": "#e87ba4",
          "tabkan": "#008300", "tabpfn": "#e34948", "mitra": "#7a5c3e"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "legend.frameon": False})

models = [m for m in NAMES if (RESULTS / f"e4_final_{m}.json").exists()]
rows = []
for m in models:
    rows += load_json(f"e4_final_{m}.json")["rows"]
R = pd.DataFrame(rows)
N_TRAIN, N_TEST = 3510, 1756  # partições sem repetição
# Testes estatísticos pareados (Friedman/Nemenyi/t corrigido) exigem as MESMAS partições para
# todos os modelos. Modelos rodados em menos partições (ex.: Mitra em 3, por limite de GPU)
# entram só na tabela de médias, com n_seeds marcado, e ficam fora dos testes.
_nseeds = R.groupby("model")["seed"].nunique()
full = [m for m in models if _nseeds[m] == _nseeds.max()]
partial = [m for m in models if m not in full]
if partial:
    print(f"Fora dos testes estatísticos (menos partições): {[(NAMES[m], int(_nseeds[m])) for m in partial]}")

# ---------------------------------------------------------------- tabela principal
metrics = ["KS", "AUROC", "AUPRC", "MSE", "CE", "F1", "recall", "precision", "accuracy"]
summ = []
for m in models:
    r = R[R.model == m]
    J = len(r)
    row = {"model": NAMES[m], "key": m, "n_seeds": J}
    for k in metrics:
        v = r[f"test_{k}"].to_numpy()
        half = stats.t.ppf(0.975, J - 1) * v.std(ddof=1) * np.sqrt(1 / J + N_TEST / N_TRAIN)  # IC corrigido
        row[f"{k}_mean"], row[f"{k}_sd"], row[f"{k}_ci"] = v.mean(), v.std(ddof=1), half
    # métricas que dependem do limiar, com o limiar escolhido na VALIDAÇÃO (se o E4 já as gerou)
    # (média sobre as partições que têm essas colunas; vt_n = quantas)
    for k in ("F1", "recall", "precision", "accuracy"):
        if f"testvt_{k}" in r and r[f"testvt_{k}"].notna().any():
            v = r[f"testvt_{k}"].dropna().to_numpy()
            row[f"{k}_vt_mean"], row[f"{k}_vt_sd"] = v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan)
            row["vt_n"] = len(v)
    if "val_threshold_KS" in r and r["val_threshold_KS"].notna().any():
        row["threshold_vt_mean"] = r["val_threshold_KS"].dropna().mean()
    for part in ("train", "val", "test"):
        row[f"MSE_{part}"] = r[f"{part}_MSE"].mean()
        row[f"CE_{part}"] = r[f"{part}_CE"].mean()
        row[f"KS_{part}"] = r[f"{part}_KS"].mean()
    row["seconds"] = r["seconds"].mean()
    summ.append(row)
S = pd.DataFrame(summ).sort_values("KS_mean", ascending=False).reset_index(drop=True)
S["in_stat_tests"] = S["key"].isin(full)
best = S[S["in_stat_tests"]].iloc[0]["key"]   # melhor entre os modelos com todas as partições

# ---------------------------------------------------------------- Friedman + Nemenyi
ks_mat = R.pivot(index="seed", columns="model", values="test_KS")[full].dropna()
fr = stats.friedmanchisquare(*[ks_mat[c] for c in full]) if len(full) >= 3 else None
ranks = ks_mat.rank(axis=1, ascending=False).mean()
k, N = len(full), len(ks_mat)
q_alpha = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}[k]
CD = q_alpha * np.sqrt(k * (k + 1) / (6 * N))

# ---------------------------------------------------------------- t corrigido vs melhor (Holm)
tests = []
for m in full:
    if m == best:
        continue
    d = (ks_mat[best] - ks_mat[m]).to_numpy()
    J = len(d)
    var = d.var(ddof=1)
    t_naive = d.mean() / np.sqrt(var / J)
    t_corr = d.mean() / np.sqrt((1 / J + N_TEST / N_TRAIN) * var) if var > 0 else np.inf
    p_naive = 2 * stats.t.sf(abs(t_naive), J - 1)
    p_corr = 2 * stats.t.sf(abs(t_corr), J - 1)
    w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    tests.append({"vs": NAMES[m], "key": m, "mean_diff_KS": d.mean(), "p_t_naive": p_naive, "p_t_corrected": p_corr,
                  "p_wilcoxon": w})
T = pd.DataFrame(tests).sort_values("p_t_corrected").reset_index(drop=True)
mm = len(T)
adj, running = [], 0
for i, p in enumerate(T["p_t_corrected"]):
    running = max(running, min(1.0, (mm - i) * p))
    adj.append(running)
T["p_holm"] = adj

# ---------------------------------------------------------------- partição 0: bootstrap e DeLong
P = {m: np.load(RESULTS / f"preds_{m}_seed0.npz") for m in models}
seed0 = []
for m in models:
    y, p = P[m]["y_test"], P[m]["p_test"]
    verify_ks(y, p)  # confere a implementação do KS nos dados reais
    ks, thr = ks_statistic(y, p)
    lo, hi = bootstrap_ci(y, p, "KS")
    alo, ahi = bootstrap_ci(y, p, "AUROC")
    z, pd_ = (np.nan, np.nan) if m == best else delong_test(y, P[best]["p_test"], p)
    from sklearn.metrics import roc_auc_score
    seed0.append({"model": NAMES[m], "KS": ks, "KS_lo": lo, "KS_hi": hi, "KS_threshold": thr,
                  "AUROC": roc_auc_score(y, p), "AUC_lo": alo, "AUC_hi": ahi, "delong_z_vs_best": z, "delong_p_vs_best": pd_})
S0 = pd.DataFrame(seed0).sort_values("KS", ascending=False)

save_json({"summary": S.to_dict("records"), "models_in_stat_tests": full,
           "models_partial": {m: int(_nseeds[m]) for m in partial}, "friedman": {"stat": fr.statistic, "p": fr.pvalue} if fr else None,
           "mean_ranks": ranks.to_dict(), "nemenyi_CD": CD, "best": best, "pairwise_vs_best": T.to_dict("records"),
           "seed0": S0.to_dict("records")}, "e5_analysis.json")
S.to_csv(RESULTS / "final_summary.csv", index=False)
print(S[["model", "KS_mean", "KS_sd", "KS_ci", "AUROC_mean", "AUPRC_mean", "MSE_test", "CE_test", "F1_mean",
         "recall_mean", "precision_mean"]].round(4).to_string())
_vt = [c for c in ("threshold_vt_mean", "F1_vt_mean", "recall_vt_mean", "precision_vt_mean", "vt_n") if c in S]
if _vt:
    print("\nCom o limiar escolhido na validação (metricas.limiar_por_ks):")
    print(S[["model"] + _vt].round(4).to_string())
print("Friedman", fr, "CD", round(CD, 3), "ranks", ranks.round(2).to_dict())
print(T.round(4).to_string())
print(S0.round(4).to_string())

# ================================================================= FIGURAS
order = list(S["key"])

# 1) KS por modelo (CDFs por classe, como nos slides)
for m in models:
    y, p = P[m]["y_test"], P[m]["p_test"]
    g, F0, F1 = ks_curves(y, p, 400)
    ks, thr = ks_statistic(y, p)
    i = np.argmin(abs(g - thr))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(g, F0, color="#2a78d6", lw=2, label="Não churn (classe 0)")
    ax.plot(g, F1, color="#eb6834", lw=2, label="Churn (classe 1)")
    f0t = np.searchsorted(np.sort(p[y == 0]), thr, side="right") / (y == 0).sum()
    f1t = np.searchsorted(np.sort(p[y == 1]), thr, side="right") / (y == 1).sum()
    ax.vlines(thr, f1t, f0t, color=INK, lw=1.5, linestyles="--")
    ax.annotate(f"KS = {ks:.3f}\n(limiar {thr:.2f})", (thr, (f0t + f1t) / 2), xytext=(10, 0),
                textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set(xlabel="Escore P(churn | x)", ylabel="Distribuição acumulada", xlim=(0, 1), ylim=(0, 1.02),
           title=f"{NAMES[m]} — curva KS no teste (partição 0)")
    ax.legend(loc="lower right")
    fig.savefig(FIG / f"ks_{m}.png"); plt.close(fig)

# 2) ROC e PR sobrepostas
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for m in order:
    y, p = P[m]["y_test"], P[m]["p_test"]
    fpr, tpr, _ = roc_curve(y, p)
    from sklearn.metrics import roc_auc_score, average_precision_score
    axes[0].plot(fpr, tpr, color=COLORS[m], lw=2, label=f"{NAMES[m]} (AUC {roc_auc_score(y, p):.3f})")
    pr, rc, _ = precision_recall_curve(y, p)
    axes[1].plot(rc, pr, color=COLORS[m], lw=2, label=f"{NAMES[m]} (AP {average_precision_score(y, p):.3f})")
axes[0].plot([0, 1], [0, 1], color=INK2, lw=1, ls=":")
axes[0].set(xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos", title="Curvas ROC — teste (partição 0)")
axes[1].axhline(P[order[0]]["y_test"].mean(), color=INK2, lw=1, ls=":")
axes[1].set(xlabel="Recall", ylabel="Precisão", title="Curvas Precision-Recall — teste (partição 0)")
for a in axes:
    a.legend(loc="lower right" if a is axes[0] else "upper right", fontsize=9)
fig.savefig(FIG / "roc_pr.png"); plt.close(fig)

# 3) Distribuição do KS nas 10 partições
fig, ax = plt.subplots(figsize=(10, 4.6))
for i, m in enumerate(order):
    v = R[R.model == m]["test_KS"].to_numpy()
    ax.boxplot(v, positions=[i], widths=0.5, patch_artist=True, showfliers=False,
               boxprops=dict(facecolor="#ffffff", edgecolor=COLORS[m], lw=2), medianprops=dict(color=COLORS[m], lw=2),
               whiskerprops=dict(color=COLORS[m]), capprops=dict(color=COLORS[m]))
    ax.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-0.12, 0.12, len(v)), v, s=14, color=COLORS[m],
               zorder=3, edgecolor="white", lw=0.5)
ax.set_xticks(range(len(order)), [NAMES[m].replace(" (", "\n(").replace("base ", "base\n").replace("Gradient ", "Gradient\n") for m in order])
_tit = "KS no teste em 10 partições independentes"
if partial:
    _tit += " (" + ", ".join(f"{NAMES[m]}: {int(_nseeds[m])}" for m in partial) + ")"
ax.set(ylabel="KS no teste", title=_tit)
fig.savefig(FIG / "ks_boxplot.png"); plt.close(fig)

# 4) Diferença crítica (Nemenyi): rank médio por modelo; faixa = [melhor, melhor + CD]
rk = ranks.sort_values()
fig, ax = plt.subplots(figsize=(8, 0.55 * k + 1.4))
ax.axvspan(rk.iloc[0], rk.iloc[0] + CD, color="#e8f1fc", zorder=0)
ax.text(rk.iloc[0] + CD, k - 0.4, f"  CD = {CD:.2f}", va="center", ha="left", fontsize=9, color=INK2)
for j, (m, r_) in enumerate(rk.items()):
    yy = k - 1 - j
    ax.plot(r_, yy, "o", color=COLORS[m], ms=9, zorder=3)
    ax.text(r_ + 0.12, yy, f"{r_:.2f}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(k), [NAMES[m] for m in rk.index][::-1])
ax.set_xlim(0.8, k + 0.2); ax.set_ylim(-0.6, k - 0.1); ax.grid(axis="y", visible=False)
ax.set_xlabel(f"Rank médio do KS no teste (1 = melhor), {N} partições")
ax.set_title(f"Friedman p = {fr.pvalue:.3f}; faixa azul: não difere do melhor (Nemenyi, α = 0,05)", fontsize=10)
fig.savefig(FIG / "critical_difference.png"); plt.close(fig)

# 5) Matrizes de confusão (limiar 0,5; partição 0) — grade 2 x 4
from sklearn.metrics import confusion_matrix
nc = len(order); ncol = 4; nrow = int(np.ceil(nc / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.0 * nrow))
axes = np.atleast_1d(axes).ravel()
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#256abf"])
for idx, (a, m) in enumerate(zip(axes, order)):
    y, p = P[m]["y_test"], P[m]["p_test"]
    cm = confusion_matrix(y, (p > 0.5).astype(int), labels=[0, 1])   # convenção do metricas.py: escore > limiar
    a.imshow(cm, cmap=cmap)
    for (i, j), v in np.ndenumerate(cm):
        a.text(j, i, f"{v}", ha="center", va="center", color="white" if v > cm.max() * 0.6 else INK, fontsize=12)
    a.set_xticks([0, 1], ["Prev. 0", "Prev. 1"])
    a.set_yticks([0, 1], ["Real 0", "Real 1"] if idx % ncol == 0 else ["", ""])
    a.grid(False); a.set_title(NAMES[m], fontsize=11)
for a in axes[nc:]:
    a.axis("off")
fig.suptitle("Matrizes de confusão no teste (partição 0, limiar 0,5)", y=1.0)
fig.tight_layout(); fig.savefig(FIG / "confusion_matrices.png"); plt.close(fig)
print("figuras salvas em", FIG)
