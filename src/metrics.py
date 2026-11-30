"""
Métricas de avaliação do pipeline.

Desde a integração com o módulo comum do grupo, TODAS as métricas por conjunto (KS, AUROC,
AUPR, MSE, entropia cruzada, matriz de confusão, precisão, recall, F1, acurácia) são
calculadas por `metricas.py` (o mesmo módulo usado nos notebooks individuais). Este arquivo
só adapta os nomes das chaves para o formato que os experimentos já usavam e acrescenta o
que é exclusivo da análise estatística (bootstrap e teste de DeLong).

    KS = max_t [ F_0(t) - F_1(t) ],

onde F_c é a distribuição acumulada empírica dos escores P(churn|x) da classe c (o gráfico
"KS Statistic Plot" dos slides). Equivale a max(TPR - FPR) da curva ROC.

Convenções (as de `metricas.py`):
  * classe prevista = 1 se escore > limiar;
  * limiar padrão 0,5; o limiar alternativo é escolhido na VALIDAÇÃO com
    `limiar_validacao` (= metricas.limiar_por_ks) e só depois aplicado no teste.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

import metricas as mt

# chaves do metricas.py -> chaves usadas nos JSONs dos experimentos (compatibilidade)
_CHAVES = {"ks": "KS", "ks_limiar": "KS_threshold", "auroc": "AUROC", "aupr": "AUPRC", "mse": "MSE",
           "entropia_cruzada": "CE", "acuracia": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "F1", "tn": "TN", "fp": "FP", "fn": "FN", "tp": "TP", "limiar": "threshold"}


def ks_statistic(y, p) -> tuple[float, float]:
    """(KS, limiar onde ocorre o máximo) — delega a metricas.ks_statistic."""
    return mt.ks_statistic(y, p)


def limiar_validacao(y_val, p_val) -> float:
    """Limiar que maximiza o KS na validação (metricas.limiar_por_ks)."""
    return mt.limiar_por_ks(y_val, p_val)


def evaluate(y, p, threshold: float = 0.5) -> dict:
    """Todas as métricas de um conjunto, calculadas por metricas.avaliar."""
    r = mt.avaliar(y, p, limiar=threshold)
    return {novo: r[velho] for velho, novo in _CHAVES.items()}


def ks_curves(y, p, n=200):
    """CDFs empíricas para o gráfico de KS (como nos slides)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float).ravel()
    grid = np.linspace(0, 1, n)
    s1, s0 = np.sort(p[y == 1]), np.sort(p[y == 0])
    return grid, np.searchsorted(s0, grid, side="right") / len(s0), np.searchsorted(s1, grid, side="right") / len(s1)


def verify_ks(y, p):
    """Confere o KS de metricas.py contra scipy.ks_2samp e max(TPR-FPR) nos dados reais."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=np.float64).ravel()
    ks, _ = ks_statistic(y, p)
    ks_scipy = stats.ks_2samp(p[y == 1], p[y == 0]).statistic
    fpr, tpr, _ = roc_curve(y, p)
    ks_roc = np.max(tpr - fpr)
    assert abs(ks - ks_scipy) < 1e-9 and abs(ks - ks_roc) < 1e-9, (ks, ks_scipy, ks_roc)
    return ks, ks_scipy, ks_roc


def bootstrap_ci(y, p, metric="KS", B=2000, seed=0, alpha=0.05):
    """IC percentil por bootstrap estratificado (reamostra dentro de cada classe)."""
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


# ---------------- DeLong (comparação de AUCs correlacionadas no mesmo teste) ----------------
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
    """Teste de DeLong (1988) para H0: AUC1 = AUC2 (amostras pareadas). Retorna (z, p-valor)."""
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
