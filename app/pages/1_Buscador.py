"""Buscador por ID y formulario de cliente nuevo."""
import pandas as pd
import streamlit as st
from ui import cargar_cartera, configurar, mostrar_decision, puntuar_cliente, version_archivos

from deep_retention import config as C
from deep_retention import inference

configurar("Buscador de clientes")
st.write("Del riesgo de fuga a una acción concreta.")
df = cargar_cartera()
por_id, nuevo = st.tabs(["Por ID", "Cliente nuevo"])
with por_id:
    identificador = st.text_input("CustomerId", placeholder="Escribe el ID del cliente")
    if identificador:
        if not identificador.strip().isdigit():
            st.warning("Introduce un CustomerId numérico entero.")
        else:
            cliente = df.loc[df[C.ID_COL] == int(identificador)]
            if cliente.empty:
                st.info("No se encontró ese CustomerId en el CSV.")
            else:
                mostrar_decision(cliente)
                with st.expander("Datos del cliente"):
                    st.dataframe(cliente[[C.ID_COL] + C.NUM_COLS + C.CAT_COLS], hide_index=True)
    else:
        st.caption(f"Consulta cualquiera de los {len(df):,} clientes del CSV.")

with nuevo:
    st.caption("Solo se solicitan variables utilizadas por el modelo.")
    referencia = df.iloc[0]
    with st.form("cliente_nuevo"):
        valores = {}
        columnas = st.columns(2)
        etiquetas = {"CreditScore": "Puntaje crediticio", "Age": "Edad", "Tenure": "Antigüedad",
                     "Balance": "Saldo ($)", "EstimatedSalary": "Salario estimado ($)"}
        for i, nombre in enumerate(C.NUM_COLS):
            entero = nombre in C.CLIENTE_ENTEROS
            minimo = 1 if nombre in C.CLIENTE_POSITIVOS else 0
            valores[nombre] = columnas[i % 2].number_input(
                etiquetas[nombre], min_value=minimo if entero else float(minimo),
                value=int(referencia[nombre]) if entero else float(referencia[nombre]),
                step=1 if entero else 1.0,
            )
        for i, (nombre, opciones) in enumerate(C.CLIENTE_CATEGORIAS.items()):
            valores[nombre] = columnas[i % 2].selectbox(nombre, opciones)
        enviado = st.form_submit_button("Evaluar cliente", type="primary")
    if enviado:
        errores = inference.validar_cliente(valores)
        if errores:
            st.session_state.pop("cliente_evaluado", None)
            for error in errores:
                st.error(error)
        else:
            st.session_state["cliente_evaluado"] = valores
    if "cliente_evaluado" in st.session_state:
        cliente = pd.DataFrame([st.session_state["cliente_evaluado"]])
        cliente["p_fuga"] = puntuar_cliente(cliente, version_archivos())
        mostrar_decision(cliente)
