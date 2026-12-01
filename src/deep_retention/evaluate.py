"""Evaluación técnica y de negocio (propuesta §6 y §10).

Evaluación complementaria: diagrama_fiabilidad y auc_por_grupo.

Evaluación de negocio: comparar_politicas() y curva_ganancia().
Ejecutar `python -m deep_retention.evaluate` para generar el informe sobre test
con los artefactos existentes, sin entrenar ni ajustar reglas con test.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import config as C
from .finance import (
    decidir,
    ganancia_esperada,
    incentivo_por_saldo,
    kpis_cartera,
    margen,
    recortar_presupuesto,
)
from .formato import formato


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


def diagrama_fiabilidad(y: ArrayLike, p_cruda: ArrayLike, p_calibrada: ArrayLike):
    """Devuelve figura de fiabilidad con bins uniformes; no ajusta calibración con test."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from sklearn.calibration import calibration_curve

    y, p_cruda = _validar_probabilidades(y, p_cruda)
    _, p_calibrada = _validar_probabilidades(y, p_calibrada)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Calibración ideal")
    for nombre, p in (("Red cruda", p_cruda), ("Red calibrada", p_calibrada)):
        real, predicha = calibration_curve(y, p, n_bins=10, strategy="uniform")
        ax.plot(predicha, real, "o-", label=f"{nombre} · ECE {formato(ece(y, p), 3)}")
    ax.set(xlabel="Probabilidad predicha media", ylabel="Frecuencia observada de fuga",
           title="Fiabilidad en test", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: formato(x, 1)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: formato(x, 1)))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def auc_por_grupo(df: pd.DataFrame, columna: str, p_col: str = "p_fuga") -> list[dict]:
    """Evalúa AUC y tamaño por grupo; AUC es None si el grupo tiene una sola clase."""
    y, _ = _validar_probabilidades(df[C.TARGET], df[p_col])
    if df[columna].isna().any():
        raise ValueError("El grupo no puede contener nulos.")
    filas = []
    for grupo, datos in df.groupby(columna, sort=True):
        auc = None if datos[C.TARGET].nunique() < 2 else float(
            roc_auc_score(datos[C.TARGET], datos[p_col])
        )
        filas.append({"grupo": str(grupo), "clientes": len(datos),
                      "salidas": int(datos[C.TARGET].sum()), "roc_auc": auc})
    return filas


def _detalle_politicas(
    df: pd.DataFrame, p_col: str, cfg: C.FinanceConfig,
) -> dict[str, pd.DataFrame]:
    requeridas = [p_col, C.TARGET, "Balance", "NumOfProducts", "HasCrCard"]
    if not df.columns.is_unique:
        raise ValueError("Las columnas no pueden estar duplicadas.")
    if faltan := set(requeridas) - set(df.columns):
        raise ValueError(f"Faltan columnas: {sorted(faltan)}")
    valores = df[requeridas].to_numpy(dtype=float)
    if not np.isfinite(valores).all():
        raise ValueError("La evaluación requiere valores finitos.")
    p, y = valores[:, 0], valores[:, 1]
    if ((p < 0) | (p > 1)).any() or not np.isin(y, [0, 1]).all():
        raise ValueError("Se requieren probabilidades entre 0 y 1 y Exited binario.")
    if (valores[:, 2] < 0).any() or not np.isin(
        valores[:, 3], C.CLIENTE_CATEGORIAS["NumOfProducts"],
    ).all():
        raise ValueError("Balance debe ser no negativo y NumOfProducts debe estar entre 1 y 4.")
    if not np.isin(valores[:, 4], [0, 1]).all():
        raise ValueError("HasCrCard debe ser binario.")
    if not cfg.catalogo or len({inc.id for inc in cfg.catalogo}) != len(cfg.catalogo):
        raise ValueError("El catálogo debe contener incentivos con identificadores únicos.")

    saldo = valores[:, 2]
    m = margen(saldo, valores[:, 3], valores[:, 4], cfg.margen)
    dec = decidir(df, p_col=p_col, cfg=cfg)
    # Las bases replican la prioridad del catálogo usada por kpis_cartera:
    # VIP → exoneración → bonificación. No filtran por rentabilidad.
    segmento = incentivo_por_saldo(saldo, cfg)

    resultados = {}
    for nombre, ids in {
        "retener_todos": np.where(p >= cfg.reglas.p_high, segmento, None),
        "umbral_fijo": np.where(p >= C.UMBRAL_BASE, segmento, None),
        "selectiva": dec["incentivo_id"].to_numpy(),
        "indiscriminada": segmento,
        "sin_intervencion": np.full(len(df), None, dtype=object),
    }.items():
        costo = pd.Series(ids).map({inc.id: inc.costo for inc in cfg.catalogo}).fillna(0)
        efect = pd.Series(ids).map({inc.id: inc.efectividad for inc in cfg.catalogo}).fillna(0)
        costo, efect = costo.to_numpy(), efect.to_numpy()
        resultados[nombre] = pd.DataFrame({
            "posicion": np.arange(len(df)),
            "cliente_indice": df.index.to_numpy(),
            "incentivo_id": ids,
            "p_fuga": p,
            "Exited": y,
            "margen": m,
            "ganancia_optima_esperada": dec["ganancia_neta"].to_numpy(),
            "costo": costo,
            "retorno_esperado": p * efect * m,
            "retorno_retrospectivo": y * efect * m,
            "ganancia_esperada": ganancia_esperada(p, m, costo, efect),
            "ganancia_retrospectiva": ganancia_esperada(y, m, costo, efect),
        })
    return resultados


def comparar_politicas(
    df_test: pd.DataFrame, p_col: str = "p_fuga", cfg: C.FinanceConfig = C.DEFAULT_FINANCE,
) -> pd.DataFrame:
    """Compara cinco políticas ordenadas por inversión creciente (empates estables).

    Retener a todos interviene a los críticos (p_high); umbral fijo usa UMBRAL_BASE.
    Ambas pagan el primer incentivo elegible del catálogo aunque G sea negativo.
    Selectiva delega exclusivamente en finance.decidir(). No actuar aporta cero.
    Indiscriminada paga el primer incentivo elegible a todos, incluso con M ≤ 0,
    sin filtrar por probabilidad. Sin intervención es el cero verdadero.

    El beneficio retrospectivo usa Exited·e·M−c: NO es un efecto causal observado,
    pues no hay resultados de campañas y la efectividad sigue siendo supuesta.
    ROI sin inversión es None. ROI marginal = delta beneficio neto / delta inversión
    frente a politica_anterior, tanto esperado como retrospectivo; es None al inicio
    o si la inversión empata. No se modifica el DataFrame recibido.

    El ROI promedio puede decrecer mientras el marginal se mantiene positivo:
    agregar beneficio con menor rendimiento que el promedio aún aumenta el beneficio
    total. No contradice G > 0, que maximiza beneficio esperado sin techo presupuestario,
    no el cociente promedio. No es una propiedad garantizada entre todas las políticas:
    la indiscriminada puede tener ROI marginal negativo. Tampoco son necesariamente
    conjuntos anidados: este marginal compara políticas completas, no clientes idénticos.
    """
    filas = []
    for politica, detalle in _detalle_politicas(df_test, p_col, cfg).items():
        intervenidos = detalle["incentivo_id"].notna()
        inversion = float(detalle["costo"].sum())
        beneficio = float(detalle["ganancia_esperada"].sum())
        retrospectivo = float(detalle["ganancia_retrospectiva"].sum())
        filas.append({
            "politica": politica,
            "clientes_analizados": len(df_test),
            "clientes_intervenidos": int(intervenidos.sum()),
            "salidas_reales_intervenidas": int(detalle.loc[intervenidos, "Exited"].sum()),
            "inversion": inversion,
            "retorno_esperado": float(detalle["retorno_esperado"].sum()),
            "beneficio_esperado": beneficio,
            "roi_esperado": beneficio / inversion if inversion else np.nan,
            "retorno_retrospectivo": float(detalle["retorno_retrospectivo"].sum()),
            "beneficio_retrospectivo": retrospectivo,
            "roi_retrospectivo": retrospectivo / inversion if inversion else np.nan,
        })
    tabla = pd.DataFrame(filas).set_index("politica").sort_values("inversion", kind="stable")
    tabla["politica_anterior"] = pd.Series(tabla.index, index=tabla.index).shift()
    tabla["delta_inversion"] = tabla["inversion"].diff()
    for tipo in ("esperado", "retrospectivo"):
        tabla[f"roi_marginal_{tipo}"] = (
            tabla[f"beneficio_{tipo}"].diff() / tabla["delta_inversion"].replace(0, np.nan)
        )
    for col in ["roi_esperado", "roi_retrospectivo", "politica_anterior", "delta_inversion",
                "roi_marginal_esperado", "roi_marginal_retrospectivo"]:
        tabla[col] = tabla[col].astype(object).where(tabla[col].notna(), None)
    return tabla


def comparar_presupuesto(
    df_test: pd.DataFrame, presupuesto: float, p_col: str = "p_fuga",
    cfg: C.FinanceConfig = C.DEFAULT_FINANCE,
) -> pd.DataFrame:
    """Compara selectiva, críticos y umbral fijo bajo el mismo techo de inversión.

    Recorta cada política por G* con finance.recortar_presupuesto, sin mirar Exited.
    Gasto efectivo puede ser menor al límite por incentivos indivisibles o falta de
    candidatos. Es un prefijo por ganancia esperada, no un óptimo de mochila ni un
    presupuesto ajustado con los resultados de test. ROI sin gasto es None.
    """
    filas = []
    for politica, detalle in _detalle_politicas(df_test, p_col, cfg).items():
        if politica not in ("selectiva", "retener_todos", "umbral_fijo"):
            continue
        dec = detalle.rename(columns={"ganancia_optima_esperada": "ganancia_neta"})
        mascara = recortar_presupuesto(dec, presupuesto).to_numpy()
        elegidos = detalle.loc[mascara]
        gasto = float(elegidos.costo.sum())
        esperado = float(elegidos.ganancia_esperada.sum())
        retrospectivo = float(elegidos.ganancia_retrospectiva.sum())
        filas.append({
            "politica": politica, "presupuesto": presupuesto,
            "clientes_intervenidos": len(elegidos), "inversion": gasto,
            "presupuesto_sin_usar": presupuesto - gasto,
            "beneficio_esperado": esperado, "beneficio_retrospectivo": retrospectivo,
            "roi_esperado": esperado / gasto if gasto else None,
            "roi_retrospectivo": retrospectivo / gasto if gasto else None,
        })
    tabla = pd.DataFrame(filas).set_index("politica")
    for col in ("roi_esperado", "roi_retrospectivo"):
        tabla[col] = tabla[col].astype(object).where(tabla[col].notna(), None)
    return tabla


def curva_ganancia(
    df_test: pd.DataFrame, p_col: str = "p_fuga", cfg: C.FinanceConfig = C.DEFAULT_FINANCE,
) -> pd.DataFrame:
    """Acumula intervenciones de cada política, ordenadas por G* esperado descendente.

    Incluye el origen sin gasto y una fila por cliente intervenido. El porcentaje usa
    toda la cartera como denominador. Empates conservan el orden de entrada; posicion
    identifica filas incluso con índices repetidos. Márgenes no positivos, sin G*,
    quedan al final de las bases. Exited solo evalúa el resultado:
    nunca selecciona clientes ni ordena la curva. El pico retrospectivo es descriptivo,
    no un punto de corte aprendido en test. Las filas sin intervención no generan gasto.
    """
    curvas = []
    for politica, detalle in _detalle_politicas(df_test, p_col, cfg).items():
        activos = detalle.loc[detalle["incentivo_id"].notna()].sort_values(
            "ganancia_optima_esperada", ascending=False, kind="stable", na_position="last",
        )
        acumulados = activos[["costo", "ganancia_esperada", "ganancia_retrospectiva"]].cumsum()
        curva = activos[["posicion", "cliente_indice", "incentivo_id",
                         "ganancia_optima_esperada", "ganancia_esperada",
                         "ganancia_retrospectiva"]].reset_index(drop=True)
        curva["clientes_intervenidos"] = np.arange(1, len(activos) + 1)
        curva["porcentaje_cartera"] = 100 * curva["clientes_intervenidos"] / max(len(df_test), 1)
        curva["inversion_acumulada"] = acumulados["costo"].to_numpy()
        curva["beneficio_esperado_acumulado"] = acumulados["ganancia_esperada"].to_numpy()
        curva["beneficio_retrospectivo_acumulado"] = acumulados["ganancia_retrospectiva"].to_numpy()
        origen = {col: 0.0 for col in curva.columns}
        origen.update(posicion=-1, cliente_indice=None, incentivo_id=None)
        curva = pd.concat([pd.DataFrame([origen]), curva], ignore_index=True)
        curva.insert(0, "politica", politica)
        curvas.append(curva)
    return pd.concat(curvas, ignore_index=True)


def main() -> None:
    """Genera JSON, CSV y figura de negocio de test sin reentrenar el modelo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .data import cargar, particionar
    from .inference import predecir

    test = particionar(cargar())["test"].copy()
    test["p_fuga"] = predecir(test)
    comparacion = comparar_politicas(test)
    curva = curva_ganancia(test)
    kpis = kpis_cartera(test, decidir(test))
    catalogo = [asdict(inc) for inc in C.DEFAULT_FINANCE.catalogo]
    for inc in catalogo:
        if not np.isfinite(inc["saldo_max"]):
            inc["saldo_max"] = None
    informe = {
        "filas_test": len(test), "semilla": C.SEED,
        "nota": "Estimación con efectividades supuestas; no mide impacto causal de campañas.",
        "reglas": asdict(C.DEFAULT_FINANCE.reglas), "umbral_base": C.UMBRAL_BASE,
        "margen": asdict(C.DEFAULT_FINANCE.margen), "catalogo": catalogo,
        "politicas": json.loads(comparacion.reset_index().to_json(orient="records")),
        "kpis_selectiva": {k: v if np.isfinite(v) else None for k, v in kpis.items()},
        "roi_marginal_definicion": "Delta beneficio neto / delta inversión respecto a la fila "
        "anterior, en orden de inversión creciente; null sin incremento de inversión.",
        "ventaja_selectiva_vs_todos": {
            "esperada": float(comparacion.loc["selectiva", "beneficio_esperado"]
                              - comparacion.loc["retener_todos", "beneficio_esperado"]),
            "retrospectiva": float(comparacion.loc["selectiva", "beneficio_retrospectivo"]
                                   - comparacion.loc["retener_todos", "beneficio_retrospectivo"]),
        },
        "ventaja_selectiva_vs_indiscriminada": {
            "esperada": float(comparacion.loc["selectiva", "beneficio_esperado"]
                              - comparacion.loc["indiscriminada", "beneficio_esperado"]),
            "retrospectiva": float(comparacion.loc["selectiva", "beneficio_retrospectivo"]
                                   - comparacion.loc["indiscriminada", "beneficio_retrospectivo"]),
        },
    }
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    C.POLICIES_PATH.write_text(
        json.dumps(informe, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    curva.to_csv(C.PROFIT_CURVE_PATH, index=False)
    fig, ejes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for politica, grupo in curva.groupby("politica", sort=False):
        for eje, tipo in zip(ejes, ("esperado", "retrospectivo"), strict=True):
            eje.plot(grupo["porcentaje_cartera"], grupo[f"beneficio_{tipo}_acumulado"],
                     label=politica.replace("_", " "))
    for eje, titulo in zip(ejes, ("Beneficio esperado", "Estimación retrospectiva"), strict=True):
        eje.set(xlabel="Cartera intervenida (%)", ylabel="Beneficio neto ($)", title=titulo)
        eje.axhline(0, color="gray", linewidth=0.7)
        eje.grid(alpha=0.2)
        eje.legend()
    fig.suptitle("Test · orden por ganancia esperada · efectividades supuestas")
    fig.tight_layout()
    fig.savefig(C.PROFIT_FIGURE_PATH, dpi=150)
    plt.close(fig)
    print(comparacion.to_string())
    print(json.dumps(informe["ventaja_selectiva_vs_todos"], indent=2))


if __name__ == "__main__":
    main()
