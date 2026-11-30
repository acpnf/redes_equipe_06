"""
E1 — Registro evolutivo do desempenho a cada etapa do pré-processamento.

Etapas (cumulativas):
  S0  one-hot + padronização (z-score), SEM oversampling
  S1  + oversampling por repetição (treino e validação)
  S1m idem S1 com MinMax[-1,1] em vez de z-score (variação de normalização)
  S2  + transformação de variáveis (log1p TotalCharges, sqrt tenure)
  S3  + variáveis agregadas (nº de serviços, ticket médio, delta de preço, flags)

Modelos: MLP baseline (1 camada, 10 neurônios, tanh, Adam 1e-3, CE, patience 20),
Gradient Boosting (sklearn, padrão) e XGBoost (padrão). 5 sementes (partições distintas).
A seleção usa somente a VALIDAÇÃO (sem oversampling na avaliação). O teste é registrado
apenas para documentação e NÃO é usado para decidir a etapa.
"""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch
torch.set_num_threads(1)
from data import load_clean, make_split, Preprocessor
from metrics import evaluate
from models import build_keras_mlp, fit_keras, keras_predict, set_seed
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier

STAGES = {"S0": dict(level=0, oversample=False, scaler="standard"),
          "S1": dict(level=0, oversample=True, scaler="standard"),
          "S1m": dict(level=0, oversample=True, scaler="minmax"),
          "S2": dict(level=1, oversample=True, scaler="standard"),
          "S3": dict(level=2, oversample=True, scaler="standard")}
SEEDS = range(5)
out = ROOT / "results" / "e1_preprocessing.json"
out.parent.mkdir(exist_ok=True, parents=True)
rows = []
df = load_clean()
for seed in SEEDS:
    s = make_split(df, seed)
    for st, cfg in STAGES.items():
        tr = s.train if cfg["oversample"] else s.train_raw
        va_fit = s.val if cfg["oversample"] else s.val_raw
        pp = Preprocessor(cfg["level"], cfg["scaler"]).fit(tr)
        Xtr, ytr = pp.transform(tr); Xvf, yvf = pp.transform(va_fit)
        Xva, yva = pp.transform(s.val_raw); Xte, yte = pp.transform(s.test)
        preds = {}
        t = time.time(); set_seed(seed)
        m = build_keras_mlp(Xtr.shape[1], 1, 10, "tanh", "adam", 1e-3, loss="ce")
        r = fit_keras(m, Xtr, ytr, Xvf, yvf, 64, 20)
        preds["MLP"] = (keras_predict(m, Xva), keras_predict(m, Xte), r["best_epoch"])
        gb = GradientBoostingClassifier(random_state=seed).fit(Xtr, ytr)
        preds["GB"] = (gb.predict_proba(Xva)[:, 1], gb.predict_proba(Xte)[:, 1], None)
        xg = XGBClassifier(random_state=seed, n_jobs=1, verbosity=0).fit(Xtr, ytr)
        preds["XGB"] = (xg.predict_proba(Xva)[:, 1], xg.predict_proba(Xte)[:, 1], None)
        for name, (pv, pt, be) in preds.items():
            ev, et = evaluate(yva, pv), evaluate(yte, pt)
            rows.append({"seed": seed, "stage": st, "model": name, "n_features": Xtr.shape[1], "best_epoch": be,
                         **{f"val_{k}": v for k, v in ev.items()}, **{f"test_{k}": v for k, v in et.items()}})
            print(seed, st, name, Xtr.shape[1], f"valKS={ev['KS']:.4f} valAUC={ev['AUROC']:.4f}", flush=True)
        json.dump(rows, open(out, "w"), indent=1)
print("DONE")
