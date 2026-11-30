# E7: compara entropia cruzada e MSE como perda (mesmas partições)
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "codigo")); sys.path.insert(0, str(ROOT / "experimentos"))
import numpy as np
import torch
torch.set_num_threads(1)
from scipy import stats
sys.argv = ["e3", "mlp", "0", "2"]
import e3_optuna as E
from utilitarios import matrices, load_json, save_json
from avaliacao import evaluate

best = load_json("e3b_reselecao_mlp.json")["chosen"]["params"]  # configuração do E3b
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
        save_json({"params": best, "rows": rows}, "e7_comparacao_perda.json")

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
save_json({"params": best, "rows": rows, "summary": summary}, "e7_comparacao_perda.json")
print(pd.DataFrame(summary).T.round(4))
print("DONE")
