"""
Carregamento, limpeza, particionamento e pré-processamento da base Telco Customer Churn.

Princípios (conforme enunciado da disciplina):
  * Particionamento estratificado POR CLASSE: 50% treino / 25% validação / 25% teste
    (slides 31-33). Conjuntos disjuntos, sem sobreposição.
  * Oversampling por repetição (repetitive oversampling) da classe minoritária
    (churn) APENAS em treino e validação; o teste mantém a distribuição natural.
  * Nenhuma estatística do teste (ou da validação) é usada para ajustar transformações
    (média/desvio, mín/máx, categorias): todos os "fit" ocorrem só no treino.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from sklearn.preprocessing import StandardScaler, MinMaxScaler

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "Telco-Customer-Churn.csv"

TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
MULTI = ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
         "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"]
CATEGORICAL = BINARY + MULTI           # 16 categóricas + 3 numéricas = 19 variáveis independentes
SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Limpeza determinística (regras sem parâmetros aprendidos -> não há vazamento)."""
    df = df.copy()
    log = {}
    # 1) identificador não é variável preditiva
    df = df.drop(columns=["customerID"])
    # 2) TotalCharges: string com 11 brancos, todos com tenure == 0 (cliente ainda não faturado).
    #    Ausência estrutural, não aleatória -> valor correto é 0.
    tc = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", np.nan))
    log["TotalCharges_missing"] = int(tc.isna().sum())
    assert (df.loc[tc.isna(), "tenure"] == 0).all()
    df["TotalCharges"] = tc.fillna(0.0)
    # 3) SeniorCitizen 0/1 -> Yes/No para padronizar o tratamento categórico
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    # 4) alvo binário
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    # 5) duplicatas exatas (X e y): removidas para impedir que a mesma linha caia em
    #    treino e teste (contaminação).
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log["duplicates_removed"] = n0 - len(df)
    if verbose:
        print(log)
    return df


# --------------------------------------------------------------------------------------
# Particionamento (slides 31-33)
# --------------------------------------------------------------------------------------
@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    seed: int
    info: dict = field(default_factory=dict)


def _oversample_by_repetition(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Repete integralmente a classe minoritária k vezes e completa o restante com uma
    amostra sem reposição, até igualar a classe majoritária (repetitive oversampling)."""
    counts = df[TARGET].value_counts()
    maj, mino = counts.idxmax(), counts.idxmin()
    d_min = df[df[TARGET] == mino]
    need = counts[maj] - counts[mino]
    k, r = divmod(need, len(d_min))
    extra = [d_min] * k
    if r:
        extra.append(d_min.iloc[rng.choice(len(d_min), size=r, replace=False)])
    out = pd.concat([df] + extra, axis=0)
    return out.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))  # "aleatorização"


def make_split(df: pd.DataFrame, seed: int = 0, oversample_val: bool = True) -> Split:
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for cls in (0, 1):
        idx = df.index[df[TARGET] == cls].to_numpy()
        idx = rng.permutation(idx)
        n = len(idx)
        n_tr, n_va = int(round(0.50 * n)), int(round(0.25 * n))
        parts["train"].append(idx[:n_tr])
        parts["val"].append(idx[n_tr:n_tr + n_va])
        parts["test"].append(idx[n_tr + n_va:])
    tr_idx, va_idx, te_idx = (np.concatenate(parts[k]) for k in ("train", "val", "test"))
    # garantia formal de disjunção
    assert not (set(tr_idx) & set(va_idx)) and not (set(tr_idx) & set(te_idx)) and not (set(va_idx) & set(te_idx))
    assert len(tr_idx) + len(va_idx) + len(te_idx) == len(df)
    train_raw, val_raw, test = df.loc[tr_idx], df.loc[va_idx], df.loc[te_idx]
    train = _oversample_by_repetition(train_raw, rng)
    val = _oversample_by_repetition(val_raw, rng) if oversample_val else val_raw.sample(frac=1, random_state=seed)
    test = test.sample(frac=1.0, random_state=seed)
    info = {
        "n_train_raw": len(train_raw), "n_val_raw": len(val_raw), "n_test": len(test),
        "n_train_os": len(train), "n_val_os": len(val),
        "churn_rate_train_raw": float(train_raw[TARGET].mean()), "churn_rate_val_raw": float(val_raw[TARGET].mean()),
        "churn_rate_test": float(test[TARGET].mean()),
        "churn_rate_train_os": float(train[TARGET].mean()), "churn_rate_val_os": float(val[TARGET].mean()),
    }
    s = Split(train=train, val=val, test=test, seed=seed, info=info)
    s.train_raw, s.val_raw = train_raw, val_raw
    return s


# --------------------------------------------------------------------------------------
# Engenharia de atributos (etapas evolutivas)
# --------------------------------------------------------------------------------------
def add_features(df: pd.DataFrame, level: int) -> pd.DataFrame:
    """level 0: só variáveis originais.
    level 1: + transformações de variáveis (log1p de TotalCharges, sqrt de tenure).
    level 2: + variáveis agregadas (nº de serviços, ticket médio histórico, desvio entre
             cobrança atual e média histórica, flags de contrato mensal/sem suporte)."""
    df = df.copy()
    if level >= 1:
        df["log_TotalCharges"] = np.log1p(df["TotalCharges"])
        df["sqrt_tenure"] = np.sqrt(df["tenure"])
    if level >= 2:
        svc = np.zeros(len(df))
        for c in SERVICES:
            svc += (df[c] == "Yes").to_numpy()
        df["n_services"] = svc
        avg = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"].clip(lower=1), df["MonthlyCharges"])
        df["avg_monthly_hist"] = avg
        df["charge_delta"] = df["MonthlyCharges"] - avg  # aumento recente de preço
        df["mtm_no_support"] = ((df["Contract"] == "Month-to-month") & (df["TechSupport"] != "Yes")).astype(float)
        df["fiber_echeck"] = ((df["InternetService"] == "Fiber optic") &
                              (df["PaymentMethod"] == "Electronic check")).astype(float)
    return df


def numeric_cols(level: int) -> list[str]:
    cols = list(NUMERIC)
    if level >= 1:
        cols += ["log_TotalCharges", "sqrt_tenure"]
    if level >= 2:
        cols += ["n_services", "avg_monthly_hist", "charge_delta", "mtm_no_support", "fiber_echeck"]
    return cols


class Preprocessor:
    """One-hot (categorias aprendidas no treino) + escalonamento ajustado no treino."""

    def __init__(self, level: int = 0, scaler: str = "standard"):
        self.level, self.scaler_name = level, scaler

    def fit(self, df: pd.DataFrame):
        d = add_features(df, self.level)
        self.num_cols = numeric_cols(self.level)
        self.categories = {c: sorted(d[c].unique().tolist()) for c in CATEGORICAL}
        X = self._encode(d)
        self.feature_names = list(X.columns)
        self.scaler = (StandardScaler() if self.scaler_name == "standard" else MinMaxScaler((-1, 1)))
        self.scaler.fit(X[self.num_cols].to_numpy(float))
        return self

    def _encode(self, d: pd.DataFrame) -> pd.DataFrame:
        out = [d[self.num_cols].astype(float)]
        for c in CATEGORICAL:
            cats = self.categories[c]
            if len(cats) == 2:      # binária -> 1 coluna 0/1 (sem redundância)
                out.append(pd.DataFrame({f"{c}={cats[1]}": (d[c] == cats[1]).astype(float)}, index=d.index))
            else:                   # multicategórica -> one-hot; categoria não vista -> vetor nulo
                out.append(pd.DataFrame({f"{c}={k}": (d[c] == k).astype(float) for k in cats}, index=d.index))
        return pd.concat(out, axis=1)

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        d = add_features(df, self.level)
        X = self._encode(d)[self.feature_names].copy()
        X[self.num_cols] = self.scaler.transform(X[self.num_cols].to_numpy(float))
        return X.to_numpy(np.float32), df[TARGET].to_numpy(np.int64)


class CategoricalCoder:
    """Para modelos com embeddings por coluna (STab): códigos inteiros por variável
    categórica (mapeamento aprendido no treino) + numéricas padronizadas."""

    def __init__(self, level: int = 0):
        self.level = level

    def fit(self, df: pd.DataFrame):
        d = add_features(df, self.level)
        self.num_cols = numeric_cols(self.level)
        self.maps = {c: {v: i for i, v in enumerate(sorted(d[c].unique()))} for c in CATEGORICAL}
        self.cardinalities = [len(self.maps[c]) + 1 for c in CATEGORICAL]  # +1 = "desconhecido"
        self.scaler = StandardScaler().fit(d[self.num_cols].to_numpy(float))
        return self

    def transform(self, df: pd.DataFrame):
        d = add_features(df, self.level)
        Xn = self.scaler.transform(d[self.num_cols].to_numpy(float)).astype(np.float32)
        Xc = np.stack([d[c].map(self.maps[c]).fillna(len(self.maps[c])).to_numpy(int) for c in CATEGORICAL], 1)
        return Xn, Xc.astype(np.int64), df[TARGET].to_numpy(np.int64)


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


if __name__ == "__main__":
    df = clean(load_raw(), verbose=True)
    print(df.shape, df[TARGET].mean())
    s = make_split(df, seed=0)
    print(s.info)
    pp = Preprocessor(level=2).fit(s.train)
    Xtr, ytr = pp.transform(s.train)
    print(Xtr.shape, len(pp.feature_names))
