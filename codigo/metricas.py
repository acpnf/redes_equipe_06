# métricas do projeto de churn (IF702)
# todos os modelos são avaliados com este módulo
# verificação: python metricas.py --verificar

from __future__ import annotations

import json
import os
import re
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

__all__ = [
    "ks_statistic", "avaliar", "avaliar_conjuntos", "limiar_por_ks", "imprimir",
    "plot_ks", "plot_roc", "plot_matriz_confusao", "plot_curvas_treino", "painel",
    "salvar_resultado", "carregar_resultados", "comparar_modelos", "resumir_execucoes",
]

EPS = 1e-15  # evita log(0) na entropia cruzada

# ordem e nomes das colunas
COLUNAS = ["ks", "auroc", "aupr", "mse", "entropia_cruzada",
           "precision", "recall", "f1", "acuracia", "tn", "fp", "fn", "tp", "limiar", "ks_limiar", "n"]
ROTULOS = {
    "ks": "KS", "auroc": "AUROC", "aupr": "AUPR", "mse": "MSE",
    "entropia_cruzada": "Entropia cruzada", "precision": "Precision", "recall": "Recall",
    "f1": "F1", "acuracia": "Acurácia", "tn": "VN", "fp": "FP", "fn": "FN", "tp": "VP",
    "limiar": "Limiar", "ks_limiar": "Limiar do KS", "n": "N",
}


# entradas
def _preparar(y_true, y_score):
    # converte rótulos e escores para vetores e valida
    y = np.asarray(y_true).ravel()
    s = np.asarray(y_score, dtype=float)
    if s.ndim == 2:
        if s.shape[1] == 2:  # sklearn: coluna da classe 1
            s = s[:, 1]
        elif s.shape[1] == 1:  # Keras: uma saída
            s = s[:, 0]
        else:
            raise ValueError(f"y_score com {s.shape[1]} colunas; esperado 1 ou 2.")
    s = s.ravel()

    # aceita True/False, Yes/No ou 0/1
    if y.dtype == bool:
        y = y.astype(int)
    elif y.dtype.kind in "OUS":
        mapa = {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0}
        y = np.array([mapa[str(v).strip().lower()] for v in y])
    y = y.astype(int)

    if len(y) != len(s):
        raise ValueError(f"y_true tem {len(y)} itens e y_score tem {len(s)}.")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError(f"y_true deve ser binário 0/1; recebido {np.unique(y)}.")
    if len(np.unique(y)) < 2:
        raise ValueError("y_true tem uma única classe; KS e AUROC não são definidos.")
    if np.isnan(s).any():
        raise ValueError("y_score contém NaN (o modelo divergiu?).")
    if s.min() < 0 or s.max() > 1:
        warnings.warn("y_score fora de [0, 1]: MSE e entropia cruzada assumem probabilidades. "
                      "Se o modelo retorna logits, aplique a sigmoide antes.")
    return y, s


# métricas
def ks_statistic(y_true, y_score):
    # calcula o KS e o limiar onde ele ocorre
    y, s = _preparar(y_true, y_score)
    s0 = np.sort(s[y == 0])
    s1 = np.sort(s[y == 1])
    limiares = np.unique(s)
    f0 = np.searchsorted(s0, limiares, side="right") / len(s0)
    f1 = np.searchsorted(s1, limiares, side="right") / len(s1)
    dif = f0 - f1
    i = int(np.argmax(dif))
    return float(dif[i]), float(limiares[i])


def avaliar(y_true, y_score, limiar: float = 0.5) -> dict:
    # calcula todas as métricas de um conjunto
    y, s = _preparar(y_true, y_score)
    y_pred = (s > limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    ks, ks_lim = ks_statistic(y, s)
    sc = np.clip(s, EPS, 1 - EPS)
    return {
        "ks": ks,
        "ks_limiar": ks_lim,
        "auroc": float(roc_auc_score(y, s)),
        "aupr": float(average_precision_score(y, s)),
        "mse": float(np.mean((y - s) ** 2)),
        "entropia_cruzada": float(-np.mean(y * np.log(sc) + (1 - y) * np.log(1 - sc))),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "acuracia": float(accuracy_score(y, y_pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "limiar": float(limiar),
        "n": int(len(y)),
    }


def limiar_por_ks(y_val, score_val) -> float:
    # escolhe o limiar que maximiza o KS na validação
    return ks_statistic(y_val, score_val)[1]


def avaliar_conjuntos(prever, conjuntos: dict, limiar: float = 0.5) -> pd.DataFrame:
    # avalia o modelo em vários conjuntos e devolve uma tabela
    linhas = {nome: avaliar(y, prever(X), limiar) for nome, (X, y) in conjuntos.items()}
    return pd.DataFrame(linhas).T[COLUNAS]


def imprimir(r: dict, titulo: str | None = None) -> None:
    # imprime as métricas
    if titulo:
        print(titulo)
    for k in ["ks", "auroc", "aupr", "mse", "entropia_cruzada", "precision", "recall", "f1", "acuracia"]:
        print(f"  {ROTULOS[k]:<18}{r[k]:.4f}")
    print(f"  {'Limiar do KS':<18}{r['ks_limiar']:.4f}")
    print(f"  Matriz de confusão (limiar {r['limiar']:.3f}; linhas = real, colunas = previsto)")
    print(f"               prev. 0   prev. 1")
    print(f"    real 0   {r['tn']:>8}  {r['fp']:>8}")
    print(f"    real 1   {r['fn']:>8}  {r['tp']:>8}")


def resumir_execucoes(resultados: list[dict]) -> pd.DataFrame:
    # média e desvio de várias execuções
    df = pd.DataFrame(resultados)
    cols = [c for c in ["ks", "auroc", "aupr", "mse", "entropia_cruzada", "precision", "recall", "f1", "acuracia"]
            if c in df]
    return pd.DataFrame({"media": df[cols].mean(), "desvio": df[cols].std(ddof=1), "n_execucoes": len(df)})


# gráficos
def _plt():
    import matplotlib.pyplot as plt
    return plt


def plot_ks(y_true, y_score, ax=None, titulo: str = "KS Statistic Plot"):
    # gráfico do KS no formato dos slides
    plt = _plt()
    y, s = _preparar(y_true, y_score)
    ks, ks_lim = ks_statistic(y, s)
    grade = np.linspace(0, 1, 1001)
    grade = np.union1d(grade, [ks_lim])
    f0 = np.searchsorted(np.sort(s[y == 0]), grade, side="right") / (y == 0).sum()
    f1 = np.searchsorted(np.sort(s[y == 1]), grade, side="right") / (y == 1).sum()
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(grade, f0, lw=2.2, label="Classe 0 (não churn)", color="#1f77b4")
    ax.plot(grade, f1, lw=2.2, label="Classe 1 (churn)", color="#ff7f0e")
    j = np.searchsorted(grade, ks_lim)
    ax.vlines(ks_lim, f1[j], f0[j], colors="k", linestyles=":", lw=2.5,
              label=f"KS: {ks:.3f} em {ks_lim:.3f}")
    ax.set(xlim=(0, 1), ylim=(0, 1.0), xlabel="Limiar", ylabel="Fração abaixo do limiar", title=titulo)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    return ax


def plot_roc(curvas: dict, ax=None, titulo: str = "Curva ROC"):
    # uma ou várias curvas ROC
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5))
    for nome, (y_true, y_score) in curvas.items():
        y, s = _preparar(y_true, y_score)
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, lw=2, label=f"{nome} (AUC {roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Aleatório")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Taxa de falsos positivos (1 − especificidade)",
           ylabel="Taxa de verdadeiros positivos (recall)", title=titulo)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)
    return ax


def plot_matriz_confusao(y_true, y_score, limiar: float = 0.5, ax=None, titulo: str | None = None):
    # matriz de confusão com contagens e porcentagens
    plt = _plt()
    y, s = _preparar(y_true, y_score)
    cm = confusion_matrix(y, (s > limiar).astype(int), labels=[0, 1])
    pct = cm / cm.sum(axis=1, keepdims=True)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    nomes = ["Não churn (0)", "Churn (1)"]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.1%}", ha="center", va="center",
                    color="white" if pct[i, j] > 0.55 else "black", fontsize=12)
    ax.set_xticks([0, 1], nomes)
    ax.set_yticks([0, 1], nomes, rotation=90, va="center")
    ax.set(xlabel="Previsto", ylabel="Real", title=titulo or f"Matriz de confusão (limiar {limiar:.2f})")
    return ax


def plot_curvas_treino(history, ax=None, titulo: str = "Curvas de erro"):
    # erro de treino e validação por época
    plt = _plt()
    h = history.history if hasattr(history, "history") else history
    tr, va = np.asarray(h["loss"]), np.asarray(h.get("val_loss", []))
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(tr, label="Treino")
    if len(va):
        ax.plot(va, label="Validação")
        b = int(np.argmin(va))
        ax.axvline(b, color="gray", ls=":", label=f"Melhor época ({b})")
    ax.set(xlabel="Época", ylabel="Loss", title=titulo)
    ax.legend()
    ax.grid(alpha=0.25)
    return ax


def painel(y_true, y_score, nome: str = "Modelo", limiar: float = 0.5, salvar_em: str | None = None):
    # KS, ROC e matriz de confusão lado a lado
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    plot_ks(y_true, y_score, ax=axs[0], titulo=f"{nome} — KS")
    plot_roc({nome: (y_true, y_score)}, ax=axs[1], titulo=f"{nome} — ROC")
    plot_matriz_confusao(y_true, y_score, limiar, ax=axs[2], titulo=f"{nome} — Matriz de confusão")
    fig.tight_layout()
    if salvar_em:
        fig.savefig(salvar_em, dpi=150, bbox_inches="tight")
    return fig


# formato comum de resultados
def _slug(nome: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", nome.lower()).strip("_")


def salvar_resultado(nome: str, y_teste, score_teste, pasta: str = "resultados",
                     y_val=None, score_val=None, limiar: float | None = None,
                     hiperparametros: dict | None = None, observacoes: str = "") -> str:
    # salva escores e métricas de um modelo
    os.makedirs(pasta, exist_ok=True)
    lim = 0.5 if limiar is None else float(limiar)
    y_t, s_t = _preparar(y_teste, score_teste)
    dados = {"y_teste": y_t, "score_teste": s_t}
    info = {
        "nome": nome,
        "data": datetime.now().isoformat(timespec="seconds"),
        "limiar": lim,
        "hiperparametros": hiperparametros or {},
        "observacoes": observacoes,
        "teste": avaliar(y_t, s_t, lim),
    }
    if y_val is not None and score_val is not None:
        y_v, s_v = _preparar(y_val, score_val)
        dados.update(y_val=y_v, score_val=s_v)
        info["validacao"] = avaliar(y_v, s_v, lim)
    base = os.path.join(pasta, _slug(nome))
    np.savez_compressed(base + ".npz", **dados)
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, default=str)
    return base


def carregar_resultados(pasta: str = "resultados") -> dict:
    # lê os resultados salvos
    out = {}
    for arq in sorted(os.listdir(pasta)):
        if arq.endswith(".json"):
            base = os.path.join(pasta, arq[:-5])
            with open(base + ".json", encoding="utf-8") as f:
                info = json.load(f)
            info["dados"] = dict(np.load(base + ".npz"))
            out[info["nome"]] = info
    return out


def comparar_modelos(pasta: str = "resultados", ordenar_por: str = "ks", salvar_figuras: bool = True):
    # compara os modelos salvos (tabela e gráficos)
    plt = _plt()
    res = carregar_resultados(pasta)
    if not res:
        raise FileNotFoundError(f"Nenhum resultado em '{pasta}'.")

    tamanhos = {n: len(r["dados"]["y_teste"]) for n, r in res.items()}
    ref = next(iter(res.values()))["dados"]["y_teste"]
    if len(set(tamanhos.values())) > 1 or any(
            not np.array_equal(r["dados"]["y_teste"], ref) for r in res.values()):
        warnings.warn(f"Os modelos não usaram o mesmo conjunto de teste: {tamanhos}. "
                      "A comparação só é justa com o mesmo split.")

    linhas = {n: avaliar(r["dados"]["y_teste"], r["dados"]["score_teste"], r["limiar"]) for n, r in res.items()}
    tabela = pd.DataFrame(linhas).T[COLUNAS].sort_values(ordenar_por, ascending=(ordenar_por in {"mse", "entropia_cruzada"}))

    fig_roc, ax = plt.subplots(figsize=(6.5, 6))
    plot_roc({n: (res[n]["dados"]["y_teste"], res[n]["dados"]["score_teste"]) for n in tabela.index},
             ax=ax, titulo="Curvas ROC — conjunto de teste")
    fig_roc.tight_layout()

    fig_ks, ax = plt.subplots(figsize=(7, 0.55 * len(tabela) + 1.5))
    t = tabela.sort_values("ks")
    ax.barh(t.index, t["ks"], color="#1f77b4")
    for i, v in enumerate(t["ks"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center")
    ax.set(xlabel="KS (teste)", title="KS por modelo", xlim=(0, min(1, t["ks"].max() * 1.15)))
    ax.grid(axis="x", alpha=0.25)
    fig_ks.tight_layout()

    if salvar_figuras:
        tabela.to_csv(os.path.join(pasta, "comparacao_teste.csv"))
        fig_roc.savefig(os.path.join(pasta, "roc_comparacao.png"), dpi=150, bbox_inches="tight")
        fig_ks.savefig(os.path.join(pasta, "ks_comparacao.png"), dpi=150, bbox_inches="tight")
    return tabela, {"roc": fig_roc, "ks": fig_ks}


# autoverificação contra scipy e sklearn
def _verificar(verbose: bool = True) -> bool:
    from scipy.stats import ks_2samp
    from sklearn.metrics import brier_score_loss, log_loss

    rng = np.random.default_rng(0)
    ok = True

    def checa(nome, a, b, tol=1e-9):
        nonlocal ok
        passou = abs(a - b) <= tol
        ok &= passou
        if verbose:
            print(f"  [{'OK' if passou else 'FALHOU'}] {nome}: {a:.6f} vs {b:.6f}")

    for caso in range(3):
        n = 3000
        y = (rng.random(n) < 0.27).astype(int)
        s = 1 / (1 + np.exp(-(rng.normal(0, 1, n) + 1.2 * y * (caso + 1) - 1)))
        if caso == 2:
            s = np.round(s, 2)  # muitos empates
        r = avaliar(y, s)
        fpr, tpr, _ = roc_curve(y, s)
        if verbose:
            print(f"Caso {caso + 1} (n={n}, empates={'sim' if caso == 2 else 'não'})")
        checa("KS vs scipy.ks_2samp", r["ks"], ks_2samp(s[y == 0], s[y == 1]).statistic)
        checa("KS vs max(TPR-FPR)", r["ks"], float(np.max(tpr - fpr)))
        checa("MSE vs brier_score_loss", r["mse"], brier_score_loss(y, s))
        checa("Entropia cruzada vs log_loss", r["entropia_cruzada"], log_loss(y, s), 1e-7)
        yp = (s > 0.5).astype(int)
        checa("F1 vs sklearn", r["f1"], f1_score(y, yp))
        checa("VP+FN = positivos", r["tp"] + r["fn"], int(y.sum()))

    # casos extremos
    y = np.array([0] * 50 + [1] * 50)
    checa("Classificador perfeito -> KS = 1", ks_statistic(y, np.r_[np.zeros(50), np.ones(50)])[0], 1.0)
    checa("Score constante -> KS = 0", ks_statistic(y, np.full(100, 0.3))[0], 0.0)
    # formatos de entrada
    p = rng.random(100)
    a = avaliar(y, p)["ks"]
    checa("Formato (n,2) sklearn", avaliar(y, np.c_[1 - p, p])["ks"], a)
    checa("Formato (n,1) Keras", avaliar(y, p[:, None])["ks"], a)
    checa("Rótulos 'Yes'/'No'", avaliar(np.where(y == 1, "Yes", "No"), p)["ks"], a)

    if verbose:
        print("\nTODAS AS VERIFICAÇÕES PASSARAM" if ok else "\nHÁ VERIFICAÇÕES COM FALHA")
    return ok


if __name__ == "__main__":
    import sys
    if "--verificar" in sys.argv:
        sys.exit(0 if _verificar() else 1)
    print("uso: import metricas as mt  |  verificação: python metricas.py --verificar")
