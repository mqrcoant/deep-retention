"""Panel financiero y comparación de políticas."""
import pandas as pd
import plotly.express as px
import streamlit as st
from ui import (
    COLORES,
    POLITICAS,
    cargar_cartera,
    configurar,
    elegir_conjunto,
    mostrar_causas_c,
    mostrar_kpis,
    tabla_politicas,
)

from deep_retention import config as C
from deep_retention import evaluate, finance

configurar("Cartera")
df = elegir_conjunto(cargar_cartera())
dec = finance.decidir(df)
kpis = finance.kpis_cartera(df, dec)
mostrar_kpis(kpis)
mostrar_causas_c(kpis)
tabla = pd.concat([df[[C.ID_COL, "p_fuga", "Balance"]], dec], axis=1)
izquierda, derecha = st.columns(2)
with izquierda:
    st.subheader("Distribución del riesgo")
    fig = px.histogram(df, x="p_fuga", labels={"p_fuga": "Probabilidad calibrada"})
    st.plotly_chart(fig, width="stretch")
with derecha:
    st.subheader("Clientes y capital por segmento")
    segmentos = tabla.groupby("segmento").agg(
        clientes=(C.ID_COL, "size"), capital=("Balance", "sum"),
    ).reindex(finance.SEGMENTOS, fill_value=0)
    segmentos["decisión"] = segmentos.index.map(finance.SEGMENTOS)
    st.dataframe(segmentos, width="stretch")
    st.plotly_chart(px.bar(segmentos.reset_index(), x="segmento", y="capital", color="segmento",
                           color_discrete_map=COLORES, labels={"capital": "Capital ($)"}),
                    width="stretch")

st.subheader("Clientes por ganancia potencial")
st.caption("G* no es beneficio ejecutado: sin intervención no hay gasto ni retorno.")
ordenada = tabla.sort_values("ganancia_neta", ascending=False, kind="stable", na_position="last")
st.dataframe(ordenada, hide_index=True, width="stretch")
st.download_button("Descargar cartera en CSV", ordenada.to_csv(index=False).encode("utf-8-sig"),
                   file_name="cartera_retencion.csv", mime="text/csv")

st.subheader("Cinco políticas · beneficio y rendimiento")
st.caption("Todos los críticos usa p_alto; indiscriminada interviene a toda la cartera. "
           "El umbral fijo es solo referencia. ROI marginal compara filas por inversión creciente.")
tabla_politicas(evaluate.comparar_politicas(df))
st.info("El retrospectivo utiliza Exited con efectividades supuestas. "
        "No es impacto causal observado. "
        "Un ROI marginal positivo aumenta el beneficio total aunque pueda bajar el ROI promedio.")

st.subheader("Curva de ganancia")
tipo = st.radio("Beneficio acumulado", ["Esperado", "Retrospectivo"], horizontal=True)
curva = evaluate.curva_ganancia(df)
columna = "beneficio_esperado_acumulado" if tipo == "Esperado" else (
    "beneficio_retrospectivo_acumulado"
)
curva["Política"] = curva.politica.map(POLITICAS)
st.plotly_chart(px.line(curva, x="porcentaje_cartera", y=columna, color="Política",
                        labels={"porcentaje_cartera": "Cartera intervenida (%)",
                                columna: "Beneficio neto acumulado ($)"},
                        hover_data=["clientes_intervenidos", "inversion_acumulada"]),
                width="stretch")
st.caption("Orden por G* esperado, sin usar Exited. El pico retrospectivo es descriptivo; "
           "no se utiliza para ajustar reglas con test.")

st.subheader("Comparación a igual presupuesto")
presupuesto = st.number_input(
    "Límite de inversión ($)", min_value=0.0, value=float(kpis["inversion"]), step=1.0,
)
st.caption("Mismo límite para selectiva, críticos y umbral fijo. Se toma el prefijo por G* "
           "hasta el primer incentivo que no cabe. El gasto efectivo puede diferir; "
           "no se fraccionan incentivos ni se resuelve una optimización de mochila.")
tabla_politicas(evaluate.comparar_presupuesto(df, presupuesto))
