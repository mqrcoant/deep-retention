"""Preprocesamiento. Se ajusta SOLO con el conjunto de entrenamiento (propuesta §3)."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def construir_preprocesador() -> ColumnTransformer:
    """StandardScaler → numéricas · OneHot → categóricas · passthrough → binarias.

    Salida: 5 numéricas + 3 binarias + 3 países + 2 géneros + 4 productos = 17 columnas.
    """
    return ColumnTransformer(
        [
            ("num", StandardScaler(), C.NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), C.CAT_COLS),
            ("bin", "passthrough", C.BIN_COLS),
        ],
        verbose_feature_names_out=False,
    )
