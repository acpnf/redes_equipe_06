"""E6 — Figuras e tabelas dos estudos E1 (pré-processamento), E2 (OFAT do MLP), E3 (Optuna)
e das curvas de treinamento (MSE/CE em treino x validação)."""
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
from exp_utils import RESULTS, load_json, save_json

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
out = {}

# ------------------------------------------------------------------ E1
r = pd.DataFrame(load_json("e1_preprocessing.json"))
stages = ["S0", "S1", "S1m", "S2", "S3"]
labels = ["S0\nbase", "S1\n+oversampling", "S1m\nMinMax", "S2\n+transformações", "S3\n+agregadas"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
tab = {}
for j, m in enumerate(["MLP", "GB", "XGB"]):
    g = r[r.model == m].groupby("stage")
    mu, sd = g["val_KS"].mean()[stages], g["val_KS"].std()[stages]
    axes[0].errorbar(range(5), mu, yerr=sd / np.sqrt(5), color=C[j], lw=2, marker="o", ms=7, capsize=3, label=m)
    rec = g["test_recall"].mean()[stages]
    axes[1].plot(range(5), rec, color=C[j], lw=2, marker="o", ms=7, label=m)
    tab[m] = {s: {"val_KS": float(mu[s]), "val_KS_sd": float(sd[s]), "test_recall": float(rec[s]),
                  "test_precision": float(g["test_precision"].mean()[s]), "test_F1": float(g["test_F1"].mean()[s])}
              for s in stages}
axes[0].set(title="KS na validação por etapa (média ± erro-padrão, 5 partições)", ylabel="KS (validação)")
axes[1].set(title="Recall no teste (limiar 0,5) por etapa", ylabel="Recall")
for a in axes:
    a.set_xticks(range(5), labels, fontsize=9)
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
fig.savefig(FIG / "e1_preprocessing.png"); plt.close(fig)
out["e1"] = tab

# ------------------------------------------------------------------ E2 OFAT
f = RESULTS / "e2_mlp_ofat_L0.json"
if f.exists():
    o = pd.DataFrame(load_json(f.name))
    facs = list(dict.fromkeys(o["factor"]))
    n = len(facs); cols = 4; rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(4.2 * cols, 3.2 * rows_))
    ofat = {}
    base = o[(o.factor == "units") & (o.label == "10")].set_index("seed")["val_KS"]
    for a, fac in zip(axes.ravel(), facs):
        s = o[o.factor == fac]
        labs = list(dict.fromkeys(s["label"]))
        g = s.groupby("label", sort=False)
        mu = g["val_KS"].mean()[labs]; se = g["val_KS"].std()[labs] / np.sqrt(g.size()[labs])
        dd = {l: (s[s.label == l].set_index("seed")["val_KS"] - base).to_numpy() for l in labs}
        dm = np.array([dd[l].mean() for l in labs]); dse = np.array([dd[l].std(ddof=1) / np.sqrt(len(dd[l])) for l in labs])
        a.bar(range(len(labs)), dm, yerr=dse, color="#2a78d6", width=0.6, capsize=3, edgecolor="white", lw=2)
        a.axhline(0, color=INK2, lw=1)
        a.set_ylim(-0.03, 0.03)
        a.set_xticks(range(len(labs)), labs, fontsize=8, rotation=20)
        a.set_title(fac, fontsize=10)
        ofat[fac] = {l: {"val_KS": float(mu[l]), "val_KS_se": float(se[l]), "delta_vs_base": float(dd[l].mean()),
                         "delta_se": float(dd[l].std(ddof=1) / np.sqrt(len(dd[l]))),
                         "best_epoch": float(g["best_epoch"].mean()[l]), "epochs_run": float(g["epochs_run"].mean()[l]),
                         "train_MSE": float(g["train_MSE"].mean()[l]), "val_MSE": float(g["val_MSE"].mean()[l]),
                         "test_MSE": float(g["test_MSE"].mean()[l]), "test_KS": float(g["test_KS"].mean()[l]),
                         "n_params": float(g["n_params"].mean()[l]),
                         "time_limit_hits": int(g["time_limit_hit"].sum()[l])} for l in labs}
    for a in axes.ravel()[n:]:
        a.axis("off")
    fig.suptitle("MLP — um fator por vez: ΔKS na validação vs. rede base 1×10 tanh/Adam (pareado por partição, média ± EP, n = 3)", y=1.01)
    fig.tight_layout(); fig.savefig(FIG / "e2_ofat.png"); plt.close(fig)
    out["ofat"] = ofat
    # curvas de treino: MSE (treino x validação) para CE e MSE como perda, partição 0
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, lossname in zip(axes, ["ce", "mse"]):
        s = o[(o.factor == "loss") & (o.label == lossname) & (o.seed == 0)].iloc[0]
        a.plot(s["curve_mse"], color=C[0], lw=2, label="Treino (MSE)")
        a.plot(s["curve_val_mse"], color=C[1], lw=2, label="Validação (MSE)")
        a.axvline(s["best_epoch"] - 1, color=INK2, ls="--", lw=1)
        a.text(s["best_epoch"] - 1, a.get_ylim()[1], " melhor época", va="top", fontsize=9, color=INK2)
        a.set(title=f"MLP base treinado com perda {'Entropia Cruzada' if lossname == 'ce' else 'MSE'}",
              xlabel="Época", ylabel="MSE")
        a.legend()
    fig.savefig(FIG / "e2_curves_ce_vs_mse.png"); plt.close(fig)

# ------------------------------------------------------------------ E3 Optuna: histórico + CE vs MSE
names = {"mlp": "MLP", "gb": "Gradient Boosting", "xgb": "XGBoost", "stab": "STab", "kan": "KAN", "tabkan": "TabKAN"}
avail = [m for m in names if (RESULTS / f"e3_optuna_{m}_L2.json").exists()]
fig, axes = plt.subplots(1, len(avail), figsize=(3.4 * len(avail), 3.2), sharey=True)
opt = {}
for a, m in zip(np.atleast_1d(axes), avail):
    js = load_json(f"e3_optuna_{m}_L2.json")
    v = np.array([t["value"] for t in js["trials"]])
    a.scatter(range(len(v)), v, s=12, color="#9ec5f4")
    a.plot(np.maximum.accumulate(v), color="#2a78d6", lw=2)
    a.set_title(names[m], fontsize=10); a.set_xlabel("Trial")
    entry = {"best_val_KS": js["best_value_val_KS"], "n_trials": len(v), "best_params": js["best_params"]}
    tr = pd.DataFrame([{**(t["params"] or {}), "value": t["value"]} for t in js["trials"]])
    if "loss" in tr and tr["loss"].nunique() == 2:
        ce, mse = tr[tr.loss == "ce"]["value"], tr[tr.loss == "mse"]["value"]
        entry["loss_ce"] = {"n": int(len(ce)), "best": float(ce.max()), "median": float(ce.median())}
        entry["loss_mse"] = {"n": int(len(mse)), "best": float(mse.max()), "median": float(mse.median())}
        entry["loss_mannwhitney_p"] = float(stats.mannwhitneyu(ce, mse).pvalue)
    opt[m] = entry
np.atleast_1d(axes)[0].set_ylabel("KS validação")
fig.suptitle("Optuna (TPE): KS de validação por trial e melhor acumulado", y=1.03)
fig.savefig(FIG / "e3_optuna_history.png"); plt.close(fig)
out["optuna"] = opt
save_json(out, "e6_studies.json")
print(json.dumps({k: v for k, v in out.items() if k != "ofat"}, indent=1, default=str)[:4000])
