"""
E2 — Estudo "um fator por vez" (OFAT) do MLP, a partir da rede base recomendada
(navalha de Occam): 1 camada, 10 neurônios, tanh, Adam, lr=1e-3, entropia cruzada,
batch 64, sem dropout/L2, patience 20, máx. 10.000 épocas.

Cada configuração é treinada com 3 sementes (partições e inicializações distintas).
Registra KS/AUROC na validação (seleção) e MSE/CE em treino, validação e teste.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
torch.set_num_threads(1)
from exp_utils import matrices, save_json
from metrics import evaluate
from models import build_keras_mlp, fit_keras, keras_predict, set_seed

BASE = dict(n_layers=1, units=10, units2=None, activation="tanh", optimizer="adam", lr=1e-3, dropout=0.0, l2=0.0,
            loss="ce", batch=64, patience=20, adaptive_lr=False)
FACTORS = {
    "units": [2, 5, 10, 20, 50, 100],
    "topology": [(2, 10, 10), (2, 20, 10), (2, 50, 20)],
    "activation": ["sigmoid", "tanh", "relu"],
    "lr": [1e-4, 1e-3, 1e-2, 1e-1],
    "optimizer": [("adam", 1e-3), ("sgd", 1e-2), ("rmsprop", 1e-3), ("adadelta", 1.0)],
    "dropout": [0.0, 0.2, 0.5],
    "l2": [0.0, 1e-4, 1e-3, 1e-2],
    "loss": ["ce", "mse"],
    "patience": [10, 20],
    "adaptive_lr": [False, True],
    "batch": [32, 64, 256],
}
SEEDS = [0, 1, 2]
LEVEL = int(sys.argv[1]) if len(sys.argv) > 1 else 0


def configs():
    for fac, vals in FACTORS.items():
        for v in vals:
            c = dict(BASE)
            if fac == "topology":
                c["n_layers"], c["units"], c["units2"] = v
                label = f"2 camadas ({v[1]},{v[2]})"
            elif fac == "optimizer":
                c["optimizer"], c["lr"] = v
                label = f"{v[0]} (lr={v[1]})"
            else:
                c[fac] = v
                label = str(v)
            yield fac, label, c


cache = {s: matrices(s, LEVEL) for s in SEEDS}
rows = []
for fac, label, c in configs():
    for seed in SEEDS:
        d = cache[seed]
        set_seed(seed)
        m = build_keras_mlp(d["Xtr"].shape[1], c["n_layers"], c["units"], c["activation"], c["optimizer"], c["lr"],
                            c["dropout"], c["l2"], c["loss"], c["units2"])
        r = fit_keras(m, d["Xtr"], d["ytr"], d["Xvf"], d["yvf"], c["batch"], c["patience"], c["adaptive_lr"],
                      time_limit=300)
        ptr, pva, pte = (keras_predict(m, d[k]) for k in ("Xtr_raw", "Xva", "Xte"))
        etr, eva, ete = evaluate(d["ytr_raw"], ptr), evaluate(d["yva"], pva), evaluate(d["yte"], pte)
        h = r["history"]
        rows.append({"factor": fac, "label": label, "seed": seed, "config": c, "best_epoch": r["best_epoch"],
                     "epochs_run": r["epochs_run"], "fit_seconds": r["fit_seconds"], "time_limit_hit": r["time_limit_hit"],
                     "n_params": int(m.count_params()),
                     **{f"train_{k}": etr[k] for k in ("KS", "AUROC", "MSE", "CE")},
                     **{f"val_{k}": eva[k] for k in ("KS", "AUROC", "MSE", "CE", "F1")},
                     **{f"test_{k}": ete[k] for k in ("KS", "AUROC", "MSE", "CE", "F1")},
                     "curve_loss": h["loss"], "curve_val_loss": h["val_loss"],
                     "curve_mse": h["mse"], "curve_val_mse": h["val_mse"]})
        print(fac, label, seed, f"valKS={eva['KS']:.4f} ep={r['best_epoch']}/{r['epochs_run']} {r['fit_seconds']:.0f}s",
              flush=True)
    save_json(rows, f"e2_mlp_ofat_L{LEVEL}.json")
print("DONE")
