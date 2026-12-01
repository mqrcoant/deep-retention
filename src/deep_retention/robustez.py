"""Incertidumbre pareada y sensibilidad financiera, sin ajustar modelos."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C
from . import evaluate, inference
from .data import cargar, particionar


def bootstrap(
    df: pd.DataFrame,
    p_logistica: np.ndarray,
    replicas: int = C.BOOTSTRAP_REPLICAS,
) -> dict:
    """IC percentiles pareados por cliente, políticas/modelos congelados y filas compartidas.

    No reajusta modelos ni selecciona por Exited. ROI se recalcula como razón de sumas.
    Condicional al test y a efectividades supuestas: no cubre incertidumbre causal ni de train.
    """
    y = df[C.TARGET].to_numpy()
    p = df.p_fuga.to_numpy()
    p_logistica = np.asarray(p_logistica)
    if len(df) == 0 or p_logistica.shape != p.shape or replicas < 1:
        raise ValueError("Se requieren filas y predicciones pareadas, y réplicas positivas.")
    evaluate.metricas(y, p_logistica)
    detalle = evaluate._detalle_politicas(df, "p_fuga", C.DEFAULT_FINANCE)
    muestras = {nombre: [] for nombre in ("diferencia_roc_auc", "diferencia_pr_auc")}
    for nombre in detalle:
        muestras[f"{nombre}_beneficio"] = []
        muestras[f"{nombre}_roi"] = []
    diferencias = ("retener_todos", "indiscriminada")
    for nombre in diferencias:
        muestras[f"selectiva_menos_{nombre}"] = []
        muestras[f"selectiva_menos_{nombre}_roi"] = []
    rng = np.random.default_rng(C.SEED)
    for _ in range(replicas):
        indices = rng.integers(0, len(df), len(df))
        if np.unique(y[indices]).size == 2:
            muestras["diferencia_roc_auc"].append(
                roc_auc_score(y[indices], p[indices])
                - roc_auc_score(y[indices], p_logistica[indices])
            )
            muestras["diferencia_pr_auc"].append(
                average_precision_score(y[indices], p[indices])
                - average_precision_score(y[indices], p_logistica[indices])
            )
        beneficios, rois = {}, {}
        for nombre, filas in detalle.items():
            neto = float(filas.ganancia_retrospectiva.to_numpy()[indices].sum())
            costo = float(filas.costo.to_numpy()[indices].sum())
            beneficios[nombre] = neto
            rois[nombre] = neto / costo if costo else None
            muestras[f"{nombre}_beneficio"].append(neto)
            if costo > 0:
                muestras[f"{nombre}_roi"].append(neto / costo)
        for nombre in diferencias:
            muestras[f"selectiva_menos_{nombre}"].append(
                beneficios["selectiva"] - beneficios[nombre]
            )
            if rois["selectiva"] is not None and rois[nombre] is not None:
                muestras[f"selectiva_menos_{nombre}_roi"].append(rois["selectiva"] - rois[nombre])
    alfa = (1 - C.INTERVALO_CONFIANZA) / 2
    intervalos = {}
    for nombre, valores in muestras.items():
        limites = np.quantile(valores, [alfa, 1 - alfa]).tolist() if valores else [None, None]
        intervalos[nombre] = {
            "inferior": limites[0],
            "superior": limites[1],
            "replicas_validas": len(valores),
            "incluye_cero": bool(limites[0] <= 0 <= limites[1]) if valores else None,
        }
    return {
        "replicas": replicas,
        "confianza": C.INTERVALO_CONFIANZA,
        "semilla": C.SEED,
        "metodo": "Bootstrap pareado por cliente, percentiles; políticas y modelos congelados.",
        "intervalos": intervalos,
    }


def sensibilidad(df: pd.DataFrame) -> dict:
    """Cruza factores de efectividad y costo, recalculando decisiones sin inferencia."""
    filas = []
    for costo in C.SENSIBILIDAD_COSTO:
        for efectividad in C.SENSIBILIDAD_EFECTIVIDAD:
            cfg = replace(
                C.DEFAULT_FINANCE,
                catalogo=tuple(
                    replace(inc, costo=inc.costo * costo, efectividad=inc.efectividad * efectividad)
                    for inc in C.DEFAULT_FINANCE.catalogo
                ),
            )
            tabla = evaluate.comparar_politicas(df, cfg=cfg)
            for nombre in ("selectiva", "retener_todos", "indiscriminada"):
                fila = tabla.loc[nombre]
                filas.append(
                    {
                        "factor_costo": costo,
                        "factor_efectividad": efectividad,
                        "politica": nombre,
                        "inversion": float(fila.inversion),
                        "beneficio_esperado": float(fila.beneficio_esperado),
                        "beneficio_retrospectivo": float(fila.beneficio_retrospectivo),
                        "roi_retrospectivo": fila.roi_retrospectivo,
                        "roi_esperado": fila.roi_esperado,
                    }
                )
    umbrales = []
    for costo in C.SENSIBILIDAD_COSTO:
        no_gana = []
        for factor in C.SENSIBILIDAD_EFECTIVIDAD:
            escenario = {
                f["politica"]: f
                for f in filas
                if f["factor_costo"] == costo and f["factor_efectividad"] == factor
            }
            if (
                escenario["selectiva"]["beneficio_retrospectivo"]
                <= (escenario["indiscriminada"]["beneficio_retrospectivo"])
            ):
                no_gana.append(factor)
        umbrales.append(
            {
                "factor_costo": costo,
                "factores_sin_ventaja": no_gana,
                "nota": "Solo rejilla evaluada; no se infiere un umbral fuera de ella.",
            }
        )
    return {"escenarios": filas, "umbrales": umbrales}


def main() -> None:
    """Lee predicciones basales trazables y genera robustez sin reentrenar."""
    test = particionar(cargar())["test"].copy()
    test["p_fuga"] = inference.predecir(test)
    if not C.PREDICCIONES_TEST_PATH.is_file():
        raise FileNotFoundError(
            "Faltan predicciones basales; no se puede deducir IC pareado de AUC."
        )
    basal = pd.read_parquet(C.PREDICCIONES_TEST_PATH).set_index(C.ID_COL)
    if not basal.index.is_unique or set(basal.index) != set(test[C.ID_COL]):
        raise ValueError("Los CustomerId de predicciones no coinciden con el test original.")
    if not np.allclose(basal.loc[test[C.ID_COL], "p_red_calibrada"], test.p_fuga,
                       atol=C.FIDELIDAD_TOLERANCIA, rtol=0):
        raise ValueError("Las predicciones guardadas no corresponden al modelo actual.")
    p_log = basal.loc[test[C.ID_COL], "p_logistica"].to_numpy()
    resultado = {"bootstrap": bootstrap(test, p_log), "sensibilidad": sensibilidad(test)}
    C.ROBUSTEZ_PATH.write_text(
        json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(resultado["bootstrap"], indent=2))


if __name__ == "__main__":
    main()
