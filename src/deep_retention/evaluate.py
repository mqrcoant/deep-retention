"""Evaluación técnica y de negocio (propuesta §6 y §10).

TODO (Hito 1):
  - metricas(y, p) → ROC-AUC, PR-AUC, Brier, ECE (10 bins)
  - diagrama_fiabilidad(y, p_cruda, p_calibrada) → reports/figures/fiabilidad.png
  - AUC por grupo (Gender, Geography) para la ablación de sesgo

TODO (Hito 2):
  - comparar_politicas(df_test) → retener a todos · umbral 0,5 · selectiva
  - curva_ganancia(df_test) → beneficio acumulado vs % de cartera intervenida
"""

from __future__ import annotations

import numpy as np


def ece(y, p, n_bins: int = 10) -> float:
    """Error de calibración esperado con bins de igual ancho."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)
