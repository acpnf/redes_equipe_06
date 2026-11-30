"""Utilitários compartilhados pelos experimentos."""
import sys, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

from data import load_clean, make_split, Preprocessor, CategoricalCoder

_DF = None


def get_df():
    global _DF
    if _DF is None:
        _DF = load_clean()
    return _DF


def matrices(seed=0, level=0, scaler="standard"):
    """Retorna dict com Xtr/ytr (oversampled), Xvf/yvf (validação oversampled, usada no early
    stopping), Xva/yva (validação sem repetição, usada na seleção) e Xte/yte (teste)."""
    s = make_split(get_df(), seed)
    pp = Preprocessor(level, scaler).fit(s.train)
    d = {}
    d["Xtr"], d["ytr"] = pp.transform(s.train)
    d["Xvf"], d["yvf"] = pp.transform(s.val)
    d["Xva"], d["yva"] = pp.transform(s.val_raw)
    d["Xte"], d["yte"] = pp.transform(s.test)
    d["Xtr_raw"], d["ytr_raw"] = pp.transform(s.train_raw)
    d["features"], d["split"], d["pp"] = pp.feature_names, s, pp
    return d


def stab_matrices(seed=0, level=0):
    s = make_split(get_df(), seed)
    cc = CategoricalCoder(level).fit(s.train)
    cat = lambda z: (np.concatenate([z[0], z[1].astype(np.float32)], 1), z[2])
    d = {}
    d["Xtr"], d["ytr"] = cat(cc.transform(s.train))
    d["Xvf"], d["yvf"] = cat(cc.transform(s.val))
    d["Xva"], d["yva"] = cat(cc.transform(s.val_raw))
    d["Xte"], d["yte"] = cat(cc.transform(s.test))
    d["Xtr_raw"], d["ytr_raw"] = cat(cc.transform(s.train_raw))
    d["coder"] = cc
    return d


def save_json(obj, name):
    with open(RESULTS / name, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(name):
    with open(RESULTS / name) as f:
        return json.load(f)


class KerasTimeLimit:
    """Callback Keras: interrompe se o treino exceder `seconds` (limite computacional, registrado)."""

    def __new__(cls, seconds):
        import keras

        class _CB(keras.callbacks.Callback):
            def on_train_begin(self, logs=None):
                self.t0, self.hit = time.time(), False

            def on_epoch_end(self, epoch, logs=None):
                if time.time() - self.t0 > seconds:
                    self.hit = True
                    self.model.stop_training = True
        return _CB()
