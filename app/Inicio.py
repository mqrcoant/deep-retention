"""Punto de entrada de la app. Ejecutar con: streamlit run app/Inicio.py"""

import streamlit as st

from deep_retention import config as C

st.set_page_config(page_title="Deep Retention", page_icon="🏦", layout="wide")

st.title("Deep Retention")
st.caption("Retención selectiva de clientes con redes neuronales")

st.markdown(
    """
**Regla de negocio.** Para cada incentivo *i*: `Gᵢ = p · eᵢ · M − cᵢ`.
Se elige el mejor y **solo se actúa si G\\* > 0**. No se usa umbral fijo de 0,5.

Usa el menú lateral:
1. **Buscador**: un cliente, su probabilidad de fuga, el porqué (SHAP) y la decisión.
2. **Cartera**: capital en riesgo, inversión, retorno y ROI.
3. **Simulador**: cambia costos y efectividades y mira el impacto al instante.
"""
)

if not C.MODEL_PATH.exists():
    st.warning("Aún no hay modelo entrenado. Ejecuta `python -m deep_retention.train`.")
