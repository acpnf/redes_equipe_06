"""
E4b — Modelos de fundação tabulares pré-treinados (in-context learning):
  * TabPFN v2 (Hollmann et al., Nature 2025) — pacote `tabpfn`, ModelVersion.V2.
  * Mitra (Amazon/AutoGluon, 2025) — `autogluon.tabular[mitra]`, modo zero-shot (sem fine-tune).

Esses modelos NÃO são treinados por gradiente no nosso problema: o conjunto de treino é
passado como contexto. Por isso usamos o treino SEM repetição (oversampling por cópia não
acrescenta informação ao contexto) e não há busca de hiperparâmetros (configuração padrão
recomendada pelos autores) — a validação é usada só para relatório.

Requer acesso a huggingface.co (pesos). Uso:
  python e4_foundation_models.py tabpfn [n_seeds]
  python e4_foundation_models.py mitra  [n_seeds]
Gera results/e4_final_<modelo>.json e preds_<modelo>_seed<k>.npz no mesmo formato do E4,
inclusive as métricas com o limiar escolhido na validação (testvt_*). Isso é importante aqui:
como o contexto NÃO tem oversampling, as probabilidades ficam na escala da prevalência real
(~26% churn) e o limiar 0,5 subestima o recall; o limiar da validação torna precisão/recall/F1
comparáveis com os modelos treinados com dados balanceados.
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from exp_utils import matrices, save_json, RESULTS
from metrics import evaluate, limiar_validacao

try:                                   # GPU se houver (Mitra na CPU leva > 30 min por partição)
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
    # Mitra via AutoGluon (zero-shot, sem fine-tuning)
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
    lim = limiar_validacao(d["yva"], preds["Xva"])          # escolhido SÓ na validação
    res["val_threshold_KS"] = lim
    for k, v in evaluate(d["yte"], preds["Xte"], threshold=lim).items():
        res[f"testvt_{k}"] = v
    rows.append(res)
    np.savez(RESULTS / f"preds_{MODEL}_seed{seed}.npz", y_test=d["yte"], p_test=preds["Xte"], y_val=d["yva"],
             p_val=preds["Xva"], y_train=d["ytr_raw"], p_train=preds["Xtr_raw"])
    if seed == 0:
        mt.salvar_resultado({"tabpfn": "TabPFN v2", "mitra": "Mitra"}[MODEL], d["yte"], preds["Xte"],
                            pasta=str(RESULTS / "metricas_comuns"), y_val=d["yva"], score_val=preds["Xva"],
                            limiar=lim, hiperparametros={"config": "default (pré-treinado)"},
                            observacoes="partição 0; contexto sem oversampling; limiar escolhido na validação")
    print(MODEL, seed, f"testKS={res['test_KS']:.4f} AUC={res['test_AUROC']:.4f} limiar_val={lim:.3f} F1={res['testvt_F1']:.4f} {res['seconds']:.0f}s", flush=True)
    save_json({"model": MODEL, "params": "default (pré-treinado)", "rows": rows}, f"e4_final_{MODEL}.json")
print("DONE")
