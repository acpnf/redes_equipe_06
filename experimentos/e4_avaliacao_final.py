# E4: avaliação final de cada modelo em 10 partições
# uso: python e4_avaliacao_final.py <modelo> 10
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "codigo"))
sys.path.insert(0, str(ROOT / "experimentos"))
import numpy as np
import torch
torch.set_num_threads(1)

MODEL = sys.argv[1]
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
# faixa opcional de sementes "a:b"
SEED_RANGE = range(*map(int, sys.argv[3].split(":"))) if len(sys.argv) > 3 else range(N_SEEDS)
PART = f"_part{SEED_RANGE.start}" if len(sys.argv) > 3 else ""
LEVEL = 2
NAMES = {"mlp": "MLP (Optuna)", "mlp_base": "MLP base 1x10", "gb": "Gradient Boosting", "xgb": "XGBoost",
         "stab": "STab", "kan": "KAN", "tabkan": "TabKAN"}
sys.argv = ["e3", "gb", "0", str(LEVEL)]
import e3_optuna as E
from utilitarios import matrices, stab_matrices, load_json, save_json, RESULTS
from avaliacao import evaluate, limiar_validacao
import metricas as mt

E.MODEL = "mlp" if MODEL == "mlp_base" else MODEL
if MODEL == "mlp_base":  # rede base 1x10
    best, SELECTION = dict(n_layers=1, units=10, units2=None, activation="tanh", optimizer="adam", lr=1e-3,
                           dropout=0.0, l2=0.0, loss="ce", batch=64, adaptive_lr=False), "referência 1x10 (Occam)"
elif (RESULTS / f"e3b_reselecao_{MODEL}.json").exists():  # usa a seleção do E3b se existir
    _ch = load_json(f"e3b_reselecao_{MODEL}.json")["chosen"]
    best, SELECTION = _ch["params"], _ch["name"]
else:
    best, SELECTION = load_json(f"e3_optuna_{MODEL}_L{LEVEL}.json")["best_params"], "optuna_best"
if MODEL in ("kan", "tabkan"):
    best["hidden"] = tuple(best["hidden"])
rows = []
for seed in SEED_RANGE:
    d = stab_matrices(seed, LEVEL) if MODEL == "stab" else matrices(seed, LEVEL)
    t0 = time.time()
    preds, info, _ = E.train_predict(best, d, seed, need=("Xtr_raw", "Xva", "Xte"))
    secs = time.time() - t0
    res = {"model": MODEL, "seed": seed, "seconds": secs, **{k: v for k, v in info.items() if k != "history"}}
    for part, X, y in (("train", "Xtr_raw", "ytr_raw"), ("val", "Xva", "yva"), ("test", "Xte", "yte")):
        for k, v in evaluate(d[y], preds[X]).items():
            res[f"{part}_{k}"] = v
    lim = limiar_validacao(d["yva"], preds["Xva"])  # limiar escolhido só na validação
    res["val_threshold_KS"] = lim
    for k, v in evaluate(d["yte"], preds["Xte"], threshold=lim).items():
        res[f"testvt_{k}"] = v
    rows.append(res)
    np.savez(RESULTS / f"previsoes_{MODEL}_particao{seed}.npz", y_test=d["yte"], p_test=preds["Xte"], y_val=d["yva"],
             p_val=preds["Xva"], y_train=d["ytr_raw"], p_train=preds["Xtr_raw"])
    if seed == 0:
        if "history" in info:
            save_json(info["history"], f"historico_{MODEL}_particao0.json")
        mt.salvar_resultado(NAMES[MODEL], d["yte"], preds["Xte"], pasta=str(RESULTS / "metricas_comuns"),
                            y_val=d["yva"], score_val=preds["Xva"], limiar=lim, hiperparametros=best,
                            observacoes=f"partição 0; seleção: {SELECTION}; limiar escolhido na validação")
    print(MODEL, seed, f"testKS={res['test_KS']:.4f} AUC={res['test_AUROC']:.4f} limiar_val={lim:.3f} F1={res['testvt_F1']:.4f} {secs:.0f}s", flush=True)
    save_json({"model": MODEL, "params": best, "selection": SELECTION, "rows": rows}, f"e4_final_{MODEL}{PART}.json")
print("DONE")
