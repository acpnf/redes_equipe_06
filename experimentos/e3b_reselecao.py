# E3b: reavalia os 5 melhores do Optuna em 3 novas partições
# uso: python e3b_reselecao.py <modelo> 5 3
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "codigo")); sys.path.insert(0, str(ROOT / "experimentos"))
import numpy as np, pandas as pd
import torch
torch.set_num_threads(1)
MODEL = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
R = int(sys.argv[3]) if len(sys.argv) > 3 else 3
LEVEL = 2
sys.argv = ["e3", MODEL, "0", str(LEVEL)]
import e3_optuna as E
from dados import make_split, Preprocessor, CategoricalCoder, _oversample_by_repetition, TARGET
from utilitarios import get_df, load_json, save_json
from avaliacao import evaluate

REFERENCE = {
    "mlp": dict(n_layers=1, units=10, units2=None, activation="tanh", optimizer="adam", lr=1e-3, dropout=0.0, l2=0.0,
                loss="ce", batch=64, adaptive_lr=False),
    "gb": dict(loss="log_loss", criterion="friedman_mse", learning_rate=0.1, n_estimators=100, subsample=1.0,
               min_samples_leaf=1, max_depth=3, max_features=None),
    "xgb": dict(learning_rate=0.3, max_depth=6, subsample=1.0, colsample_bytree=1.0, min_child_weight=1.0,
                reg_lambda=1.0, reg_alpha=1e-4, gamma=1e-4),
}


def inner_matrices(rep):
    # nova divisão do treino + validação da partição 0
    s = make_split(get_df(), 0)
    dev = pd.concat([s.train_raw, s.val_raw])
    rng = np.random.default_rng(1000 + rep)
    tr_idx, va_idx = [], []
    for cls in (0, 1):
        idx = rng.permutation(dev.index[dev[TARGET] == cls].to_numpy())
        n_tr = int(round(len(idx) * 2 / 3))
        tr_idx.append(idx[:n_tr]); va_idx.append(idx[n_tr:])
    tr_raw, va_raw = dev.loc[np.concatenate(tr_idx)], dev.loc[np.concatenate(va_idx)]
    assert not set(tr_raw.index) & set(s.test.index) and not set(va_raw.index) & set(s.test.index)
    tr, va = _oversample_by_repetition(tr_raw, rng), _oversample_by_repetition(va_raw, rng)
    d = {}
    if MODEL == "stab":
        cc = CategoricalCoder(LEVEL).fit(tr)
        cat = lambda z: (np.concatenate([z[0], z[1].astype(np.float32)], 1), z[2])
        d["Xtr"], d["ytr"] = cat(cc.transform(tr)); d["Xvf"], d["yvf"] = cat(cc.transform(va))
        d["Xva"], d["yva"] = cat(cc.transform(va_raw)); d["coder"] = cc
    else:
        pp = Preprocessor(LEVEL).fit(tr)
        d["Xtr"], d["ytr"] = pp.transform(tr); d["Xvf"], d["yvf"] = pp.transform(va)
        d["Xva"], d["yva"] = pp.transform(va_raw)
    return d


js = load_json(f"e3_optuna_{MODEL}_L{LEVEL}.json")
trials = sorted(js["trials"], key=lambda t: -t["value"])
cands, seen = [], set()
for t in trials:
    key = str(t["params"])
    if key not in seen:
        seen.add(key); cands.append({"name": f"optuna#{t['number']}", "params": t["params"], "ks0": t["value"]})
    if len(cands) == K:
        break
if MODEL in REFERENCE:
    ref = REFERENCE[MODEL]
    preds, _, _ = E.train_predict(ref, E.D, 0)
    cands.append({"name": "referência", "params": ref, "ks0": evaluate(E.D["yva"], preds["Xva"])["KS"]})

inner = [inner_matrices(r) for r in range(1, R + 1)]
rows = []
for c in cands:
    p = dict(c["params"])
    if MODEL in ("kan", "tabkan"):
        p["hidden"] = tuple(p["hidden"])
    ks = [c["ks0"]]
    for r, d in enumerate(inner, 1):
        t0 = time.time()
        preds, info, _ = E.train_predict(p, d, r)
        ks.append(evaluate(d["yva"], preds["Xva"])["KS"])
        print(MODEL, c["name"], f"rep{r} KS={ks[-1]:.4f} {time.time()-t0:.0f}s", flush=True)
    rows.append({"name": c["name"], "params": c["params"], "ks_per_split": ks, "ks_mean": float(np.mean(ks)),
                 "ks_mean_inner_only": float(np.mean(ks[1:])), "ks_sd": float(np.std(ks, ddof=1))})
    print(MODEL, c["name"], f"mean={np.mean(ks):.4f} (opt split {ks[0]:.4f}, extra {np.mean(ks[1:]):.4f})", flush=True)
best = max(rows, key=lambda r: r["ks_mean"])
save_json({"model": MODEL, "K": K, "R": R, "candidates": rows, "chosen": best}, f"e3b_reselecao_{MODEL}.json")
print("CHOSEN", best["name"], best["ks_mean"], best["params"])
