"""Evaluación técnica y de negocio (propuesta §6 y §10).

Pendientes de evaluación técnica complementaria:
  - diagrama_fiabilidad(y, p_cruda, p_calibrada) → reports/figures/fiabilidad.png
  - AUC por grupo (Gender, Geography) para la ablación de sesgo

TODO (Hito 2):
  - comparar_politicas(df_test) → retener a todos · umbral 0,5 · selectiva
  - curva_ganancia(df_test) → beneficio acumulado vs % de cartera intervenida
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _validar_probabilidades(
    y: ArrayLike, p: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or y.shape != p.shape or y.size == 0:
        raise ValueError("y y p deben ser vectores no vacíos de igual longitud.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y debe contener solo etiquetas binarias 0 y 1.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p debe contener probabilidades finitas entre 0 y 1.")
    return y, p


def ece(y: ArrayLike, p: ArrayLike, n_bins: int = 10) -> float:
    """Error de calibración esperado con bins de igual ancho."""
    y, p = _validar_probabilidades(y, p)
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError("n_bins debe ser un entero positivo.")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def metricas(y: ArrayLike, p: ArrayLike) -> dict[str, float]:
    """Calcula ROC-AUC, PR-AUC (average precision), Brier y ECE de 10 bins.

    Exige ambas clases para que ROC-AUC esté definida. No aplica umbrales de decisión.
    Devuelve floats nativos que pueden serializarse directamente a JSON.
    """
    y, p = _validar_probabilidades(y, p)
    if np.unique(y).size != 2:
        raise ValueError("Se necesitan ambas clases para calcular ROC-AUC.")
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p),
    }
