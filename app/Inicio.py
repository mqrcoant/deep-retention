"""Entrada de la app: streamlit run app/Inicio.py."""
import streamlit as st
from ui import configurar, version_archivos

from deep_retention import config as C

configurar("Retener donde crea valor")
st.caption("Probabilidad calibrada + margen del cliente + costo del incentivo")
st.markdown("Para cada incentivo: **Gᵢ = p · eᵢ · M − cᵢ**. Se elige el mejor y se interviene "
            "solo con ganancia positiva y respetando la probabilidad mínima.")
version_archivos()
st.success("Los datos y los tres artefactos están disponibles.")
st.write(f"Riesgo crítico desde {C.DEFAULT_FINANCE.reglas.p_high:.0%}; "
         f"mínimo de intervención {C.DEFAULT_FINANCE.reglas.p_min:.0%}.")
st.page_link("pages/1_Buscador.py", label="Consultar un cliente", icon="🔎")
st.write("Busca por CustomerId o evalúa un cliente nuevo con su decisión e incentivo.")
st.page_link("pages/2_Cartera.py", label="Analizar la cartera", icon="📊")
st.write("Revisa capital, beneficio, políticas y comparación bajo un mismo presupuesto.")
st.page_link("pages/3_Simulador.py", label="Simular una campaña", icon="🎛️")
st.write("Cambia costos, efectividades y margen sobre probabilidades guardadas.")
st.info("Las efectividades son supuestos. El retrospectivo usa salidas reales, "
        "pero no demuestra el impacto causal de una campaña.")
