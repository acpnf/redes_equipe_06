"""
E3 — Busca de hiperparâmetros com Optuna (TPE), uma por modelo.

Uso: python e3_optuna.py <modelo> <n_trials> <nivel_preproc> [time_budget_s]
  modelo ∈ {mlp, gb, xgb, stab, kan, tabkan}

Objetivo: MAXIMIZAR o KS na validação (sem repetição) da partição semente 0.
O teste NUNCA é consultado aqui. Estudos persistidos em SQLite (backup automático e
retomada em caso de interrupção).
"""
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch
torch.set_num_threads(1)
import optuna
from exp_utils import matrices, stab_matrices, save_json, RESULTS
from metrics import evaluate
from models import (build_keras_mlp, fit_keras, keras_predict, fit_torch, torch_predict, set_seed,
                    PyKANClassifier, TabKANClassifier)

MODEL, N_TRIALS, LEVEL = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
BUDGET = float(sys.argv[4]) if len(sys.argv) > 4 else None
SEED = 0
D = stab_matrices(SEED, LEVEL) if MODEL == "stab" else matrices(SEED, LEVEL)


def suggest(trial):
    t = trial
    if MODEL == "mlp":
        p = dict(n_layers=t.suggest_int("n_layers", 1, 2), units=t.suggest_int("units", 2, 128, log=True),
                 activation=t.suggest_categorical("activation", ["sigmoid", "tanh", "relu"]),
                 optimizer=t.suggest_categorical("optimizer", ["adam", "sgd", "rmsprop", "adadelta"]),
                 dropout=t.suggest_float("dropout", 0.0, 0.5), loss=t.suggest_categorical("loss", ["ce", "mse"]),
                 batch=t.suggest_categorical("batch", [32, 64, 128, 256]),
                 adaptive_lr=t.suggest_categorical("adaptive_lr", [False, True]))
        p["units2"] = t.suggest_int("units2", 2, 64, log=True) if p["n_layers"] == 2 else None
        p["lr"] = (t.suggest_float("lr_adadelta", 1e-2, 1.0, log=True) if p["optimizer"] == "adadelta"
                   else t.suggest_float("lr", 1e-4, 1e-1, log=True))
        p["l2"] = t.suggest_float("l2", 1e-6, 1e-2, log=True) if t.suggest_categorical("use_l2", [False, True]) else 0.0
        return p
    if MODEL == "gb":
        return dict(loss="log_loss", criterion="friedman_mse",
                    learning_rate=t.suggest_float("learning_rate", 5e-3, 0.3, log=True),
                    n_estimators=t.suggest_int("n_estimators", 50, 800, log=True),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 200, log=True),
                    max_depth=t.suggest_int("max_depth", 1, 6),
                    max_features=t.suggest_categorical("max_features", [None, "sqrt"]))
    if MODEL == "xgb":
        return dict(learning_rate=t.suggest_float("learning_rate", 5e-3, 0.3, log=True),
                    max_depth=t.suggest_int("max_depth", 1, 8),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                    min_child_weight=t.suggest_float("min_child_weight", 0.5, 50, log=True),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-3, 100, log=True),
                    reg_alpha=t.suggest_float("reg_alpha", 1e-4, 10, log=True),
                    gamma=t.suggest_float("gamma", 1e-4, 5, log=True))
    if MODEL == "stab":
        return dict(dim=t.suggest_categorical("dim", [8, 16, 32]), depth=t.suggest_int("depth", 1, 3),
                    heads=t.suggest_categorical("heads", [2, 4]),
                    attn_dropout=t.suggest_float("attn_dropout", 0.0, 0.3),
                    ff_dropout=t.suggest_float("ff_dropout", 0.0, 0.3), U=t.suggest_categorical("U", [2, 4]),
                    cases=t.suggest_categorical("cases", [1, 4, 8, 16]),
                    lr=t.suggest_float("lr", 1e-4, 3e-3, log=True),
                    weight_decay=t.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
                    batch=t.suggest_categorical("batch", [256, 512]),
                    sample_size=t.suggest_categorical("sample_size", [8, 16, 32]),
                    loss=t.suggest_categorical("loss", ["ce", "mse"]))
    if MODEL == "kan":
        nl = t.suggest_int("n_hidden_layers", 1, 2)
        h = t.suggest_int("hidden", 2, 16, log=True)
        return dict(hidden=(h,) * nl, grid=t.suggest_categorical("grid", [3, 5, 7, 10]), k=t.suggest_int("k", 2, 3),
                    lr=t.suggest_float("lr", 1e-4, 1e-2, log=True),
                    weight_decay=t.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                    batch=t.suggest_categorical("batch", [64, 128, 256]), loss=t.suggest_categorical("loss", ["ce", "mse"]))
    if MODEL == "tabkan":
        nl = t.suggest_int("n_hidden_layers", 1, 2)
        h = t.suggest_int("hidden", 4, 64, log=True)
        return dict(variant=t.suggest_categorical("variant", ["chebyshev", "fourier"]), hidden=(h,) * nl,
                    order=t.suggest_int("order", 2, 6), dropout=t.suggest_float("dropout", 0.0, 0.5),
                    lr=t.suggest_float("lr", 1e-4, 1e-2, log=True),
                    weight_decay=t.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                    batch=t.suggest_categorical("batch", [64, 128, 256]), loss=t.suggest_categorical("loss", ["ce", "mse"]))
    raise ValueError(MODEL)


def train_predict(p, d, seed, need=("Xva",)):
    """Treina com hiperparâmetros p e devolve probabilidades para as chaves pedidas + info."""
    set_seed(seed)
    info = {}
    if MODEL == "mlp":
        m = build_keras_mlp(d["Xtr"].shape[1], p["n_layers"], p["units"], p["activation"], p["optimizer"], p["lr"],
                            p["dropout"], p["l2"], p["loss"], p["units2"])
        r = fit_keras(m, d["Xtr"], d["ytr"], d["Xvf"], d["yvf"], p["batch"], 20, p["adaptive_lr"], time_limit=300)
        info = {k: r[k] for k in ("best_epoch", "epochs_run", "fit_seconds", "time_limit_hit")}
        info["history"] = r["history"]
        pred = lambda X: keras_predict(m, X)
    elif MODEL == "gb":
        from sklearn.ensemble import GradientBoostingClassifier
        m = GradientBoostingClassifier(random_state=seed, **p).fit(d["Xtr"], d["ytr"])
        pred = lambda X: m.predict_proba(X)[:, 1]
    elif MODEL == "xgb":
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=3000, early_stopping_rounds=50, eval_metric="logloss", random_state=seed,
                          n_jobs=1, verbosity=0, **p)
        m.fit(d["Xtr"], d["ytr"], eval_set=[(d["Xvf"], d["yvf"])], verbose=False)
        info["best_iteration"] = int(m.best_iteration)
        pred = lambda X: m.predict_proba(X)[:, 1]
    else:
        if MODEL == "stab":
            from stab_model import STab
            cc = d["coder"]
            net = STab(categories=cc.cardinalities, num_continuous=len(cc.num_cols), dim=p["dim"], depth=p["depth"],
                       heads=p["heads"], dim_head=16, attn_dropout=p["attn_dropout"], ff_dropout=p["ff_dropout"],
                       U=p["U"], cases=p["cases"])
            kw = dict(kl_weight=0.01, mc_val=2, patience=10, time_limit=300, grad_clip=5.0)
            mc = p["sample_size"]
        elif MODEL == "kan":
            net = PyKANClassifier(d["Xtr"].shape[1], p["hidden"], p["grid"], p["k"], seed=seed)
            kw, mc = dict(patience=20, time_limit=600), 1
        else:
            net = TabKANClassifier(d["Xtr"].shape[1], p["variant"], p["hidden"], p["order"], p["dropout"])
            kw, mc = dict(patience=20, time_limit=600), 1
        r = fit_torch(net, d["Xtr"], d["ytr"], d["Xvf"], d["yvf"], loss=p["loss"], lr=p["lr"],
                      weight_decay=p["weight_decay"], batch_size=p["batch"], seed=seed, **kw)
        info = {k: r[k] for k in ("best_epoch", "epochs_run", "fit_seconds")}
        info["history"] = r["history"]
        info["n_params"] = int(sum(q.numel() for q in net.parameters()))
        pred = lambda X: torch_predict(net, X, mc_samples=mc)
        m = net
    return {k: pred(d[k]) for k in need}, info, m


def objective(trial):
    p = suggest(trial)
    t0 = time.time()
    preds, info, _ = train_predict(p, D, SEED)
    ev = evaluate(D["yva"], preds["Xva"])
    for k in ("AUROC", "MSE", "CE", "F1"):
        trial.set_user_attr(f"val_{k}", ev[k])
    for k, v in info.items():
        if k != "history":
            trial.set_user_attr(k, v)
    trial.set_user_attr("params_full", json.loads(json.dumps(p)))
    trial.set_user_attr("seconds", time.time() - t0)
    print(f"[{MODEL}] trial {trial.number} KS={ev['KS']:.4f} AUC={ev['AUROC']:.4f} {time.time()-t0:.0f}s {p}", flush=True)
    return ev["KS"]


if __name__ == "__main__":
    storage = f"sqlite:///{RESULTS}/optuna.db"
    study = optuna.create_study(study_name=f"{MODEL}_L{LEVEL}", storage=storage, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=6 if MODEL == "stab" else 10),
                                load_if_exists=True)
    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=max(0, N_TRIALS - done), timeout=BUDGET)
    best = study.best_trial
    out = {"model": MODEL, "level": LEVEL, "best_value_val_KS": best.value, "best_params": best.user_attrs["params_full"],
           "best_attrs": {k: v for k, v in best.user_attrs.items() if k != "params_full"},
           "n_trials": len(study.trials),
           "trials": [{"number": t.number, "value": t.value, "params": t.user_attrs.get("params_full"),
                       **{k: v for k, v in t.user_attrs.items() if k != "params_full"}}
                      for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]}
    save_json(out, f"e3_optuna_{MODEL}_L{LEVEL}.json")
    print("BEST", best.value, best.user_attrs["params_full"])
    print("DONE")
