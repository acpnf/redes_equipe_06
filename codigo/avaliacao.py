# métricas do pipeline: usa o metricas.py e acrescenta bootstrap e DeLong
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

import metricas as mt

# converte os nomes das chaves do metricas.py
_CHAVES = {"ks": "KS", "ks_limiar": "KS_threshold", "auroc": "AUROC", "aupr": "AUPRC", "mse": "MSE",
           "entropia_cruzada": "CE", "acuracia": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "F1", "tn": "TN", "fp": "FP", "fn": "FN", "tp": "TP", "limiar": "threshold"}


def ks_statistic(y, p) -> tuple[float, float]:
    # calcula o KS e o limiar onde ele ocorre
    return mt.ks_statistic(y, p)


def limiar_validacao(y_val, p_val) -> float:
    # escolhe o limiar que maximiza o KS na validação
    return mt.limiar_por_ks(y_val, p_val)


def evaluate(y, p, threshold: float = 0.5) -> dict:
    # calcula todas as métricas de um conjunto
    r = mt.avaliar(y, p, limiar=threshold)
    return {novo: r[velho] for velho, novo in _CHAVES.items()}


def ks_curves(y, p, n=200):
    # curvas acumuladas para o gráfico do KS
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float).ravel()
    grid = np.linspace(0, 1, n)
    s1, s0 = np.sort(p[y == 1]), np.sort(p[y == 0])
    return grid, np.searchsorted(s0, grid, side="right") / len(s0), np.searchsorted(s1, grid, side="right") / len(s1)


def verify_ks(y, p):
    # confere o KS contra o scipy e contra a curva ROC
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=np.float64).ravel()
    ks, _ = ks_statistic(y, p)
    ks_scipy = stats.ks_2samp(p[y == 1], p[y == 0]).statistic
    fpr, tpr, _ = roc_curve(y, p)
    ks_roc = np.max(tpr - fpr)
    assert abs(ks - ks_scipy) < 1e-9 and abs(ks - ks_roc) < 1e-9, (ks, ks_scipy, ks_roc)
    return ks, ks_scipy, ks_roc


def bootstrap_ci(y, p, metric="KS", B=2000, seed=0, alpha=0.05):
    # intervalo de confiança por bootstrap
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float).ravel()
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    f = {"KS": lambda yy, pp: ks_statistic(yy, pp)[0], "AUROC": roc_auc_score}[metric]
    vals = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        vals[b] = f(y[idx], p[idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


# teste de DeLong
def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2


def delong_test(y, p1, p2):
    # teste de DeLong para comparar duas AUCs
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    y = y[order]
    preds = np.vstack([np.asarray(p1).ravel()[order], np.asarray(p2).ravel()[order]])
    m = int(y.sum())
    n = len(y) - m
    pos, neg = preds[:, :m], preds[:, m:]
    k = preds.shape[0]
    tx = np.array([_compute_midrank(pos[r]) for r in range(k)])
    ty = np.array([_compute_midrank(neg[r]) for r in range(k)])
    tz = np.array([_compute_midrank(preds[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    l = np.array([1, -1])
    z = (aucs[0] - aucs[1]) / np.sqrt(l @ s @ l)
    return float(z), float(2 * stats.norm.sf(abs(z)))
