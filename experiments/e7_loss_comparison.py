"""
E7 — Entropia cruzada x MSE como função de perda de treinamento (comparação pareada).

A melhor configuração de MLP (Optuna) é treinada com perda CE e com perda MSE nas mesmas
10 partições/sementes; todo o resto é idêntico. Mede MSE e CE em treino/validação/teste e
o KS. Teste pareado: t corrigido (Nadeau-Bengio) e Wilcoxon.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import torch
torch.set_num_threads(1)
from scipy import stats
sys.argv = ["e3", "mlp", "0", "2"]
import e3_optuna as E
from exp_utils import matrices, load_json, save_json
from metrics import evaluate

best = load_json("e3b_reselect_mlp.json")["chosen"]["params"]  # configuração da seleção robusta (E3b)
rows = []
for seed in range(10):
    d = matrices(seed, 2)
    for loss in ("ce", "mse"):
        p = dict(best, loss=loss)
        preds, info, _ = E.train_predict(p, d, seed, need=("Xtr_raw", "Xva", "Xte"))
        r = {"seed": seed, "loss": loss, "best_epoch": info["best_epoch"], "epochs_run": info["epochs_run"]}
        for part, X, y in (("train", "Xtr_raw", "ytr_raw"), ("val", "Xva", "yva"), ("test", "Xte", "yte")):
            ev = evaluate(d[y], preds[X])
            for k in ("KS", "AUROC", "MSE", "CE", "F1"):
                r[f"{part}_{k}"] = ev[k]
        rows.append(r)
        print(seed, loss, f"testKS={r['test_KS']:.4f} testMSE={r['test_MSE']:.4f} ep={r['best_epoch']}", flush=True)
        save_json({"params": best, "rows": rows}, "e7_loss_comparison.json")

import pandas as pd
R = pd.DataFrame(rows)
summary = {}
for k in ("test_KS", "test_AUROC", "test_MSE", "test_CE", "train_MSE", "val_MSE", "best_epoch"):
    a = R[R.loss == "ce"].set_index("seed")[k]; b = R[R.loss == "mse"].set_index("seed")[k]
    dlt = (a - b).to_numpy(); J = len(dlt)
    tc = dlt.mean() / np.sqrt((1 / J + 0.5) * dlt.var(ddof=1)) if dlt.var(ddof=1) > 0 else 0
    summary[k] = {"ce_mean": a.mean(), "mse_mean": b.mean(), "diff": dlt.mean(),
                  "p_t_corrected": 2 * stats.t.sf(abs(tc), J - 1),
                  "p_wilcoxon": stats.wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0}
save_json({"params": best, "rows": rows, "summary": summary}, "e7_loss_comparison.json")
print(pd.DataFrame(summary).T.round(4))
print("DONE")
