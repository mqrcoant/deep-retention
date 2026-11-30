"""Escenarios de campaña sobre probabilidades cacheadas."""
from dataclasses import replace

import pandas as pd
import streamlit as st
from ui import (
    cargar_cartera,
    configurar,
    dinero,
    elegir_conjunto,
    mostrar_causas_c,
    porcentaje,
)

from deep_retention import config as C
from deep_retention import finance

configurar("Simulador de campaña")
st.write("Explora costos, efectividades y margen sobre las probabilidades ya calculadas.")
df = elegir_conjunto(cargar_cartera())
base = C.DEFAULT_FINANCE


def restablecer() -> None:
    """Borra controles del escenario; conserva datos y predicciones cacheados."""
    for clave in list(st.session_state):
        if clave.startswith("sim_"):
            del st.session_state[clave]


st.button("Restablecer valores", on_click=restablecer)


def control(nombre: str, campo: str, valor: float, clave: str) -> float:
    """Construye sliders a partir de los rangos centralizados en config."""
    minimo, maximo, paso = C.SIMULADOR_RANGOS[campo]
    return st.slider(nombre, min_value=minimo, max_value=maximo, value=float(valor),
                     step=paso, key=clave)


incentivos = []
st.subheader("Incentivos")
for columna, incentivo in zip(st.columns(len(base.catalogo)), base.catalogo, strict=True):
    with columna:
        st.markdown(f"**{incentivo.nombre}**")
        costo = control("Costo ($)", "costo", incentivo.costo, f"sim_costo_{incentivo.id}")
        efectividad = control("Efectividad", "efectividad", incentivo.efectividad,
                              f"sim_efectividad_{incentivo.id}")
        incentivos.append(replace(incentivo, costo=costo, efectividad=efectividad))

st.subheader("Reglas y margen")
columnas = st.columns(2)
with columnas[0]:
    p_min = control("Probabilidad mínima de intervención", "p_min", base.reglas.p_min, "sim_p_min")
    st.caption(f"Se permite hasta el umbral crítico ({base.reglas.p_high:.0%}) para conservar "
               "las dos causas de Salida Permitida.")
    spread = control("Spread sobre saldo", "spread", base.margen.spread, "sim_spread")
    fee = control("Ingreso por producto ($)", "fee_per_product", base.margen.fee_per_product,
                  "sim_fee")
with columnas[1]:
    tarjeta = control("Ingreso por tarjeta ($)", "card_income", base.margen.card_income,
                      "sim_tarjeta")
    servicio = control("Costo de servicio ($)", "service_cost", base.margen.service_cost,
                       "sim_servicio")
cfg = C.FinanceConfig(
    margen=replace(base.margen, spread=spread, fee_per_product=fee, card_income=tarjeta,
                   service_cost=servicio),
    catalogo=tuple(incentivos), reglas=replace(base.reglas, p_min=p_min),
)
original = finance.kpis_cartera(df, finance.decidir(df), cfg=base)
simulado = finance.kpis_cartera(df, finance.decidir(df, cfg=cfg), cfg=cfg)
beneficio_base = original["retorno_esperado"] - original["inversion"]
beneficio_sim = simulado["retorno_esperado"] - simulado["inversion"]
st.subheader("Impacto esperado")
cols = st.columns(3)
cols[0].metric("Beneficio neto simulado", dinero(beneficio_sim),
               delta=dinero(beneficio_sim - beneficio_base))
cols[1].metric("ROI simulado", porcentaje(simulado["roi"]))
cols[2].metric("Inversión simulada", dinero(simulado["inversion"]),
               delta=dinero(simulado["inversion"] - original["inversion"]), delta_color="inverse")
st.dataframe(pd.DataFrame({
    "Configuración": ["Base", "Simulada"],
    "Intervenidos": [original["clientes_intervenidos"], simulado["clientes_intervenidos"]],
    "Inversión ($)": [original["inversion"], simulado["inversion"]],
    "Beneficio neto esperado ($)": [beneficio_base, beneficio_sim],
    "ROI esperado": [porcentaje(original["roi"]), porcentaje(simulado["roi"])],
}), hide_index=True, width="stretch")
mostrar_causas_c(simulado)
st.caption("Los controles cambian solo este escenario. Las probabilidades y los parámetros base "
           "se conservan; mover sliders no vuelve a ejecutar la red. Horizonte y elegibilidad "
           "de incentivos se mantienen según la configuración base.")
