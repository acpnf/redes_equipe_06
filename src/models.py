"""
Construção e treinamento dos modelos.

Protocolo comum a todas as redes (enunciado, slides 24 e 27):
  * máximo de 10.000 épocas, parada antecipada por "patience" (max fail) monitorando a
    perda no conjunto de VALIDAÇÃO, restaurando os pesos da melhor época;
  * perda de treinamento configurável: entropia cruzada (CE) ou erro quadrático médio (MSE)
    sobre a saída sigmoide.
"""
from __future__ import annotations

import os
import copy
import time
import numpy as np

os.environ.setdefault("KERAS_BACKEND", "torch")
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_EPOCHS = 10_000


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ======================================================================================
# MLP em Keras (recomendação da disciplina)
# ======================================================================================
def build_keras_mlp(input_dim, n_layers=1, units=10, activation="tanh", optimizer="adam", lr=1e-3,
                    dropout=0.0, l2=0.0, loss="ce", units2=None):
    import keras
    from keras import layers, regularizers
    reg = regularizers.l2(l2) if l2 > 0 else None
    inp = keras.Input((input_dim,))
    h = inp
    sizes = [units] + ([units2 or units] if n_layers == 2 else [])
    for u in sizes:
        h = layers.Dense(u, activation=activation, kernel_regularizer=reg)(h)
        if dropout > 0:
            h = layers.Dropout(dropout)(h)
    out = layers.Dense(1, activation="sigmoid", kernel_regularizer=reg)(h)
    model = keras.Model(inp, out)
    opt = {"adam": keras.optimizers.Adam, "sgd": lambda learning_rate: keras.optimizers.SGD(learning_rate, momentum=0.9),
           "rmsprop": keras.optimizers.RMSprop, "adadelta": keras.optimizers.Adadelta}[optimizer](learning_rate=lr)
    model.compile(optimizer=opt, loss="binary_crossentropy" if loss == "ce" else "mse",
                  metrics=[keras.metrics.MeanSquaredError(name="mse"),
                           keras.metrics.BinaryCrossentropy(name="ce")])
    return model


def fit_keras(model, Xtr, ytr, Xva, yva, batch_size=64, patience=20, adaptive_lr=False, max_epochs=MAX_EPOCHS,
              verbose=0, time_limit=None):
    import keras
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)]
    if adaptive_lr:
        cbs.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(3, patience // 4),
                                                     min_lr=1e-6))
    tl = None
    if time_limit:
        from exp_utils import KerasTimeLimit
        tl = KerasTimeLimit(time_limit)
        cbs.append(tl)
    t0 = time.time()
    hist = model.fit(Xtr, ytr.astype("float32").reshape(-1, 1), validation_data=(Xva, yva.astype("float32").reshape(-1, 1)), epochs=max_epochs,
                     batch_size=batch_size, callbacks=cbs, verbose=verbose, shuffle=True)
    h = hist.history
    best = int(np.argmin(h["val_loss"]))
    return {"history": {k: [float(v) for v in vals] for k, vals in h.items()}, "best_epoch": best + 1,
            "epochs_run": len(h["val_loss"]), "fit_seconds": time.time() - t0,
            "time_limit_hit": bool(tl.hit) if tl else False}


def keras_predict(model, X):
    return model.predict(X, verbose=0, batch_size=4096).ravel()


# ======================================================================================
# Treinador PyTorch genérico (STab, KAN, TabKAN)
# ======================================================================================
def _loss(logits, y, kind):
    if kind == "ce":
        return F.binary_cross_entropy_with_logits(logits, y)
    return F.mse_loss(torch.sigmoid(logits), y)


@torch.no_grad()
def torch_predict(model, X, mc_samples=1, batch=4096):
    model.eval()
    X = torch.as_tensor(X)
    out = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        p = sum(torch.sigmoid(model(xb).reshape(-1)) for _ in range(mc_samples)) / mc_samples
        out.append(p)
    return torch.cat(out).numpy()


def fit_torch(model, Xtr, ytr, Xva, yva, loss="ce", optimizer="adamw", lr=1e-3, weight_decay=0.0,
              batch_size=128, patience=20, max_epochs=MAX_EPOCHS, kl_weight=0.0, mc_val=1,
              grad_clip=None, seed=0, verbose=False, time_limit=None):
    set_seed(seed)
    Xtr_t, ytr_t = torch.as_tensor(Xtr), torch.as_tensor(ytr, dtype=torch.float32)
    Xva_t, yva_t = torch.as_tensor(Xva), torch.as_tensor(yva, dtype=torch.float32)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = {"adamw": lambda: torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay),
           "adam": lambda: torch.optim.Adam(params, lr=lr, weight_decay=weight_decay),
           "sgd": lambda: torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay),
           "rmsprop": lambda: torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay)}[optimizer]()
    best, best_state, wait = np.inf, None, 0
    hist = {"loss": [], "val_loss": [], "mse": [], "val_mse": [], "ce": [], "val_ce": []}
    n = len(Xtr_t)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        tot, tot_mse, tot_ce = 0.0, 0.0, 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            logits = model(xb).reshape(-1)
            l = _loss(logits, yb, loss)
            if kl_weight > 0 and hasattr(model, "kl_loss"):
                l = (1 - kl_weight) * l + kl_weight * model.kl_loss()
            opt.zero_grad()
            l.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            with torch.no_grad():
                pb = torch.sigmoid(logits)
                tot += float(l) * len(idx)
                tot_mse += float(F.mse_loss(pb, yb, reduction="sum"))
                tot_ce += float(F.binary_cross_entropy(pb.clamp(1e-7, 1 - 1e-7), yb, reduction="sum"))
        pv = torch.as_tensor(torch_predict(model, Xva_t, mc_samples=mc_val)).clamp(1e-7, 1 - 1e-7)
        v_mse = float(F.mse_loss(pv, yva_t))
        v_ce = float(F.binary_cross_entropy(pv, yva_t))
        v_loss = v_ce if loss == "ce" else v_mse
        hist["loss"].append(tot / n); hist["val_loss"].append(v_loss)
        hist["mse"].append(tot_mse / n); hist["val_mse"].append(v_mse)
        hist["ce"].append(tot_ce / n); hist["val_ce"].append(v_ce)
        if v_loss < best - 1e-6:
            best, wait, best_ep = v_loss, 0, ep + 1
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
        if verbose and ep % 10 == 0:
            print(f"ep {ep+1} loss {tot/n:.4f} val {v_loss:.4f}")
        if time_limit and time.time() - t0 > time_limit:
            break
    model.load_state_dict(best_state)
    return {"history": hist, "best_epoch": best_ep, "epochs_run": ep + 1, "fit_seconds": time.time() - t0}


# ======================================================================================
# KAN (pykan, Liu et al. 2024/2025 — versão 0.2.x "MultKAN") e TabKAN (Eslamian et al. 2025)
# ======================================================================================
class PyKANClassifier(nn.Module):
    """KAN de B-splines do pacote oficial pykan; entrada reescalada para o domínio do grid."""

    def __init__(self, in_dim, hidden=(8,), grid=5, k=3, seed=0):
        super().__init__()
        from kan import KAN
        self.kan = KAN(width=[in_dim, *hidden, 1], grid=grid, k=k, seed=seed, auto_save=False,
                       save_act=False, symbolic_enabled=False, grid_range=[-3, 3], device="cpu")

    def forward(self, x):
        return self.kan(x).reshape(-1)


class TabKANClassifier(nn.Module):
    """Variantes do pacote oficial `tabkan` (ChebyshevKAN / FourierKAN), última camada linear."""

    def __init__(self, in_dim, variant="chebyshev", hidden=(16,), order=3, dropout=0.0):
        super().__init__()
        import tabkan
        layers = [in_dim, *hidden, 1]
        if variant == "chebyshev":
            self.net = tabkan.ChebyshevKAN(layers, [order] * (len(layers) - 2))
        elif variant == "fourier":
            self.net = tabkan.FourierKAN(layers, [order] * (len(layers) - 2))
        else:
            raise ValueError(variant)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.net(self.drop(x)).reshape(-1)
