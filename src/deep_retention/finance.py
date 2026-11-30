"""Motor financiero de decisión (propuesta §7).

    G_i = p · e_i · M − c_i        i* = argmax G_i        actuar solo si G_i* > 0

No depende de TensorFlow: recibe probabilidades ya calibradas. Así la app y el
simulador recalculan decisiones en milisegundos sin volver a ejecutar la red.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .config import DEFAULT_FINANCE, FinanceConfig, MarginAssumptions

SEGMENTOS = {
    "A": "Retención Prioritaria",
    "B": "Retención Automatizada",
    "C": "Salida Permitida",
    "V": "Vigilancia",
    "D": "Sin Acción Requerida",
}


def margen(saldo, n_productos, tiene_tarjeta, sup: MarginAssumptions | None = None):
    """Margen esperado del cliente en el horizonte. Acepta escalares o arrays."""
    sup = sup or DEFAULT_FINANCE.margen
    anual = (
        sup.spread * np.asarray(saldo, dtype=float)
        + sup.fee_per_product * np.asarray(n_productos, dtype=float)
        + sup.card_income * np.asarray(tiene_tarjeta, dtype=float)
        - sup.service_cost
    )
    return sup.horizon_years * anual


def ganancia_esperada(p, m, costo: float, efectividad: float):
    """Ganancia neta esperada de aplicar un incentivo: p·e·M − c."""
    return np.asarray(p, dtype=float) * efectividad * np.asarray(m, dtype=float) - costo


def incentivo_por_saldo(
    saldo: ArrayLike, cfg: FinanceConfig = DEFAULT_FINANCE,
) -> NDArray[np.object_]:
    """Primer incentivo elegible del catálogo por saldo, sin mirar riesgo ni margen.

    Devuelve None donde no hay elegibilidad; nunca aplica un incentivo fuera de dominio.
    El orden del catálogo determina la prioridad de la política indiscriminada.
    """
    saldo = np.asarray(saldo, dtype=float)
    ids = np.full(saldo.shape, None, dtype=object)
    for inc in cfg.catalogo:
        elegible = pd.isna(ids) & (saldo >= inc.saldo_min) & (saldo < inc.saldo_max)
        ids[elegible] = inc.id
    return ids


def decidir(
    df: pd.DataFrame,
    p_col: str = "p_fuga",
    cfg: FinanceConfig = DEFAULT_FINANCE,
) -> pd.DataFrame:
    """Decide la acción para cada cliente.

    Requiere las columnas ``p_col``, ``Balance``, ``NumOfProducts`` y ``HasCrCard``.
    Devuelve un DataFrame con el mismo índice y las columnas:
    margen, incentivo_id, incentivo, ganancia_neta, costo, segmento, decision.
    ``ganancia_neta`` es G* (el mejor G_i elegible) aunque no se actúe; NaN si M ≤ 0.
    """
    p = df[p_col].to_numpy(dtype=float)
    saldo = df["Balance"].to_numpy(dtype=float)
    m = margen(saldo, df["NumOfProducts"], df["HasCrCard"], cfg.margen)
    r = cfg.reglas

    # Matriz G (n_clientes × n_incentivos); −inf donde no es elegible o M ≤ 0
    g = np.full((len(df), len(cfg.catalogo)), -np.inf)
    for j, inc in enumerate(cfg.catalogo):
        elegible = (saldo >= inc.saldo_min) & (saldo < inc.saldo_max) & (m > 0)
        g[elegible, j] = ganancia_esperada(p[elegible], m[elegible], inc.costo, inc.efectividad)

    hay_opcion = np.isfinite(g).any(axis=1)
    j_best = np.where(hay_opcion, g.argmax(axis=1), -1)
    g_best = np.where(hay_opcion, g.max(axis=1, initial=-np.inf), np.nan)

    actuar = hay_opcion & (g_best > 0) & (p >= r.p_min)

    seg = np.where(p >= r.p_high, "C", np.where(p < r.p_low, "D", "V"))  # sin intervención
    seg = np.where(m <= 0, "C", seg)                                       # deficitario
    seg_inc = np.array([inc.segmento for inc in cfg.catalogo])
    seg = np.where(actuar, seg_inc[np.clip(j_best, 0, None)], seg)

    ids = np.array([inc.id for inc in cfg.catalogo])
    nombres = np.array([inc.nombre for inc in cfg.catalogo])
    costos = np.array([inc.costo for inc in cfg.catalogo])
    jj = np.clip(j_best, 0, None)

    return pd.DataFrame(
        {
            "margen": m,
            "incentivo_id": np.where(actuar, ids[jj], None),
            "incentivo": np.where(actuar, nombres[jj], "Sin intervención"),
            "ganancia_neta": g_best,
            "costo": np.where(actuar, costos[jj], 0.0),
            "segmento": seg,
            "decision": [SEGMENTOS[s] for s in seg],
        },
        index=df.index,
    )


def kpis_cartera(
    df: pd.DataFrame,
    dec: pd.DataFrame,
    p_col: str = "p_fuga",
    cfg: FinanceConfig = DEFAULT_FINANCE,
) -> dict[str, float]:
    """Indicadores del informe ejecutivo (propuesta §10 y Hito 2.1).

    ahorro_por_no_retener suma el costo indiscriminado en M ≤ 0, que la selectiva
    nunca paga (≥ 0 con los costos del catálogo). diferencia_vs_criticos conserva
    costo de intervenir críticos menos inversión selectiva: puede ser negativa
    y NO es un ahorro. El segmento C se divide sin solapamientos: primero M ≤ 0,
    luego M > 0 y p ≥ p_high sin intervención; los primeros no dependen del riesgo.
    df y dec deben corresponder a las mismas filas, en el mismo orden.
    """
    p = df[p_col].to_numpy(dtype=float)
    saldo = df["Balance"].to_numpy(dtype=float)
    intervenido = dec["incentivo_id"].notna().to_numpy()
    efectividades = {i.id: i.efectividad for i in cfg.catalogo}
    efect = dec["incentivo_id"].map(efectividades).fillna(0).to_numpy()

    critico = p >= cfg.reglas.p_high
    inversion = float(dec["costo"].sum())
    retorno = float((p * efect * dec["margen"].to_numpy())[intervenido].sum())

    costos_base = pd.Series(incentivo_por_saldo(saldo, cfg)).map(
        {inc.id: inc.costo for inc in cfg.catalogo}
    ).fillna(0).to_numpy()
    segmento_c = dec["segmento"].to_numpy() == "C"
    no_positivo = dec["margen"].to_numpy() <= 0
    c_margen = segmento_c & no_positivo
    c_riesgo = segmento_c & ~no_positivo & critico & ~intervenido
    return {
        "clientes_analizados": int(len(df)),
        "clientes_criticos": int(critico.sum()),
        "clientes_intervenidos": int(intervenido.sum()),
        "capital_riesgo_critico": float(saldo[critico].sum()),
        "capital_rescatable": float((saldo * p * efect)[intervenido].sum()),
        "inversion": inversion,
        "retorno_esperado": retorno,
        "roi": (retorno - inversion) / inversion if inversion > 0 else float("nan"),
        "ahorro_por_no_retener": float(costos_base[no_positivo].sum()),
        "diferencia_vs_criticos": float(costos_base[critico].sum()) - inversion,
        "clientes_segmento_c": int(segmento_c.sum()),
        "capital_segmento_c": float(saldo[segmento_c].sum()),
        "clientes_c_margen_no_positivo": int(c_margen.sum()),
        "capital_c_margen_no_positivo": float(saldo[c_margen].sum()),
        "clientes_c_sin_incentivo_rentable": int(c_riesgo.sum()),
        "capital_c_sin_incentivo_rentable": float(saldo[c_riesgo].sum()),
    }


def recortar_presupuesto(dec: pd.DataFrame, presupuesto: float) -> pd.Series:
    """Selecciona un prefijo de intervenciones por G* descendente bajo un límite común.

    Requiere incentivo_id, costo y ganancia_neta. No usa Exited. Empates estables;
    no divide incentivos ni salta clientes: se detiene ante el primero que no cabe.
    No resuelve una mochila óptima. Devuelve una máscara alineada por posición e índice,
    incluso con índices repetidos. Admite incentivos gratuitos y ninguna intervención.
    """
    if not np.isfinite(presupuesto) or presupuesto < 0:
        raise ValueError("El presupuesto debe ser finito y no negativo.")
    costos = dec["costo"].to_numpy(dtype=float)
    if not np.isfinite(costos).all() or (costos < 0).any():
        raise ValueError("Los costos deben ser finitos y no negativos.")
    posiciones = np.flatnonzero(dec["incentivo_id"].notna().to_numpy())
    orden = pd.Series(dec["ganancia_neta"].to_numpy()[posiciones], index=posiciones)
    orden = orden.sort_values(ascending=False, kind="stable", na_position="last").index.to_numpy()
    elegidos = np.zeros(len(dec), dtype=bool)
    elegidos[orden[np.cumsum(costos[orden]) <= presupuesto]] = True
    return pd.Series(elegidos, index=dec.index, name="intervenir")
