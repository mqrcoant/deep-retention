"""Motor financiero de decisión (propuesta §7).

    G_i = p · e_i · M − c_i        i* = argmax G_i        actuar solo si G_i* > 0

No depende de TensorFlow: recibe probabilidades ya calibradas. Así la app y el
simulador recalculan decisiones en milisegundos sin volver a ejecutar la red.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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
    """Indicadores del informe ejecutivo (propuesta §10)."""
    p = df[p_col].to_numpy(dtype=float)
    saldo = df["Balance"].to_numpy(dtype=float)
    intervenido = dec["incentivo_id"].notna().to_numpy()
    efectividades = {i.id: i.efectividad for i in cfg.catalogo}
    efect = dec["incentivo_id"].map(efectividades).fillna(0).to_numpy()

    critico = p >= cfg.reglas.p_high
    inversion = float(dec["costo"].sum())
    retorno = float((p * efect * dec["margen"].to_numpy())[intervenido].sum())

    # "Retener a todos": mejor incentivo elegible (o bonificación) a cada crítico
    costo_todos = float(
        sum(
            next((i.costo for i in cfg.catalogo if i.elegible(s)), cfg.catalogo[-1].costo)
            for s in saldo[critico]
        )
    )
    return {
        "clientes_analizados": int(len(df)),
        "clientes_criticos": int(critico.sum()),
        "clientes_intervenidos": int(intervenido.sum()),
        "capital_riesgo_critico": float(saldo[critico].sum()),
        "capital_rescatable": float((saldo * p * efect)[intervenido].sum()),
        "inversion": inversion,
        "retorno_esperado": retorno,
        "roi": (retorno - inversion) / inversion if inversion > 0 else float("nan"),
        "ahorro_salida_permitida": costo_todos - inversion,
    }
