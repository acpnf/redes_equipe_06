"""
E8 — Resultados no formato comum do grupo (metricas.py), a partir dos escores JÁ salvos.

Não treina nada: lê results/preds_<modelo>_seed0.npz (partição 0) e
  1. roda a autoverificação do metricas.py (KS, MSE, CE, F1 contra scipy/sklearn);
  2. confere que o KS do metricas.py é idêntico ao KS registrado no E4 (results/e4_final_*.json);
  3. escolhe o limiar na VALIDAÇÃO (metricas.limiar_por_ks) e compara, no teste, as métricas
     que dependem do limiar com limiar 0,5 x limiar da validação;
  4. salva cada modelo com metricas.salvar_resultado em results/metricas_comuns/;
  5. gera o painel KS + ROC + matriz de confusão de cada modelo (figures/painel_<modelo>.png)
     e a comparação final com metricas.comparar_modelos (tabela + ROC sobrepostas + barras de KS).

Uso: python experiments/e8_metricas_comuns.py
(Depois de rodar TabPFN/Mitra, rode de novo: eles entram automaticamente.)
"""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import metricas as mt

RESULTS, FIG = ROOT / "results", ROOT / "figures"
PASTA = RESULTS / "metricas_comuns"
NAMES = {"mlp": "MLP (Optuna)", "mlp_base": "MLP base 1x10", "gb": "Gradient Boosting", "xgb": "XGBoost",
         "stab": "STab", "kan": "KAN", "tabkan": "TabKAN", "tabpfn": "TabPFN v2", "mitra": "Mitra"}

print("1) Autoverificação do metricas.py")
assert mt._verificar(verbose=False), "metricas.py falhou na autoverificação"
print("   todas as verificações passaram\n")

linhas = []
for m, nome in NAMES.items():
    f = RESULTS / f"preds_{m}_seed0.npz"
    if not f.exists():
        continue
    P = np.load(f)
    y_te, s_te, y_va, s_va = P["y_test"], P["p_test"], P["y_val"], P["p_val"]

    # 2) mesmo KS que o pipeline registrou no E4 (implementação anterior)
    e4 = json.load(open(RESULTS / f"e4_final_{m}.json"))
    r0 = next(r for r in e4["rows"] if r["seed"] == 0)
    ks_novo = mt.ks_statistic(y_te, s_te)[0]
    assert abs(ks_novo - r0["test_KS"]) < 1e-9, (m, ks_novo, r0["test_KS"])

    # 3) limiar escolhido na validação, aplicado no teste
    lim = mt.limiar_por_ks(y_va, s_va)
    a05, avt = mt.avaliar(y_te, s_te, 0.5), mt.avaliar(y_te, s_te, lim)
    linhas.append({"modelo": nome, "ks": a05["ks"], "auroc": a05["auroc"], "mse": a05["mse"],
                   "entropia_cruzada": a05["entropia_cruzada"], "limiar_validacao": lim,
                   **{f"{k}_0.5": a05[k] for k in ("precision", "recall", "f1", "acuracia")},
                   **{f"{k}_lim_val": avt[k] for k in ("precision", "recall", "f1", "acuracia")}})

    # 4) formato comum
    mt.salvar_resultado(nome, y_te, s_te, pasta=str(PASTA), y_val=y_va, score_val=s_va, limiar=lim,
                        hiperparametros=e4.get("params") if isinstance(e4.get("params"), dict) else {"config": e4.get("params")},
                        observacoes=f"partição 0; seleção: {e4.get('selection', '-')}; limiar escolhido na validação")

    # 5) painel individual
    fig = mt.painel(y_te, s_te, nome=nome, limiar=lim, salvar_em=str(FIG / f"painel_{m}.png"))
    plt.close(fig)

print(f"2) KS do metricas.py idêntico ao registrado no E4 para os {len(linhas)} modelos\n")
T = pd.DataFrame(linhas).sort_values("ks", ascending=False).set_index("modelo")
T.to_csv(RESULTS / "e8_limiar_validacao.csv")
print("3) Teste (partição 0): limiar 0,5 x limiar escolhido na validação")
print(T.round(4).to_string(), "\n")

tabela, figs = mt.comparar_modelos(str(PASTA))
for fg in figs.values():
    plt.close(fg)
print("4-5) Comparação no formato comum (metricas.comparar_modelos):")
print(tabela[["ks", "auroc", "mse", "entropia_cruzada", "precision", "recall", "f1", "acuracia", "limiar"]].round(4).to_string())
print(f"\nArquivos: {PASTA.relative_to(ROOT)}/ (json/npz por modelo, comparacao_teste.csv, roc_comparacao.png, "
      f"ks_comparacao.png) e figures/painel_<modelo>.png")
print("DONE")
