"""Carga, validación y partición del dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def cargar(path: Path | str = C.DATA_RAW) -> pd.DataFrame:
    """Lee el CSV, valida el esquema y añade las variables derivadas."""
    df = pd.read_csv(path)
    faltan = set(C.EXPECTED_RAW_COLS) - set(df.columns)
    if faltan:
        raise ValueError(f"Faltan columnas en {path}: {sorted(faltan)}")
    if df[C.ID_COL].duplicated().any():
        raise ValueError("CustomerId duplicado")
    if df[C.EXPECTED_RAW_COLS].isna().any().any():
        raise ValueError("Hay valores nulos en el dataset")
    df = df.copy()
    df["saldo_cero"] = (df["Balance"] == 0).astype(int)
    return df


def matriz_modelo(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve solo las columnas que entran a la red. Nunca incluye LEAKAGE_COLS."""
    x = df[C.FEATURE_COLS].copy()
    assert not set(C.LEAKAGE_COLS) & set(x.columns), "Fuga de datos: Complain en X"
    return x


def particionar(df: pd.DataFrame, seed: int = C.SEED) -> dict[str, pd.DataFrame]:
    """Split estratificado train/val/test según C.SPLIT (70/15/15)."""
    test = C.SPLIT["test"]
    val_rel = C.SPLIT["val"] / (1 - test)
    resto, te = train_test_split(df, test_size=test, stratify=df[C.TARGET], random_state=seed)
    tr, va = train_test_split(resto, test_size=val_rel, stratify=resto[C.TARGET], random_state=seed)
    return {"train": tr, "val": va, "test": te}
