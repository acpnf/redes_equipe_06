# E4b: TabPFN v2 e Mitra (modelos pré-treinados) em 10 partições
# uso: python e4b_modelos_fundacao.py <tabpfn|mitra> 10
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "codigo"))
import numpy as np
from utilitarios import matrices, save_json, RESULTS
from avaliacao import evaluate, limiar_validacao

try:  # usa GPU se houver
    import torch
    _GPU = torch.cuda.is_available()
except ImportError:
    _GPU = False
import metricas as mt

MODEL = sys.argv[1]
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
LEVEL = 2


def make_model(seed):
    if MODEL == "tabpfn":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=("cuda" if _GPU else "cpu"), random_state=seed,
                                                          ignore_pretraining_limits=True)
        return clf
    if MODEL == "mitra":
        return None
    raise ValueError(MODEL)


def fit_predict(d, seed):
    Xc, yc = d["Xtr_raw"], d["ytr_raw"]
    if MODEL == "tabpfn":
        clf = make_model(seed).fit(Xc, yc)
        return lambda X: clf.predict_proba(X)[:, 1]
    # Mitra pelo AutoGluon, sem ajuste fino
    import pandas as pd
    from autogluon.tabular import TabularPredictor
    cols = [f"f{i}" for i in range(Xc.shape[1])]
    tr = pd.DataFrame(Xc, columns=cols); tr["y"] = yc
    pred = TabularPredictor(label="y", problem_type="binary", eval_metric="roc_auc", verbosity=0,
                            path=str(RESULTS / f"ag_mitra_{seed}")).fit(
        tr, hyperparameters={"MITRA": {"fine_tune": False}}, num_gpus=(1 if _GPU else 0))
    return lambda X: pred.predict_proba(pd.DataFrame(X, columns=cols))[1].to_numpy()


rows = []
for seed in range(N_SEEDS):
    d = matrices(seed, LEVEL)
    t0 = time.time()
    f = fit_predict(d, seed)
    preds = {k: f(d[k]) for k in ("Xtr_raw", "Xva", "Xte")}
    res = {"model": MODEL, "seed": seed, "seconds": time.time() - t0}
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
        mt.salvar_resultado({"tabpfn": "TabPFN v2", "mitra": "Mitra"}[MODEL], d["yte"], preds["Xte"],
                            pasta=str(RESULTS / "metricas_comuns"), y_val=d["yva"], score_val=preds["Xva"],
                            limiar=lim, hiperparametros={"config": "default (pré-treinado)"},
                            observacoes="partição 0; contexto sem oversampling; limiar escolhido na validação")
    print(MODEL, seed, f"testKS={res['test_KS']:.4f} AUC={res['test_AUROC']:.4f} limiar_val={lim:.3f} F1={res['testvt_F1']:.4f} {res['seconds']:.0f}s", flush=True)
    save_json({"model": MODEL, "params": "default (pré-treinado)", "rows": rows}, f"e4_final_{MODEL}.json")
print("DONE")
