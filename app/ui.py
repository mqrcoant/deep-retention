"""Presentación y caché compartidas por las vistas de Streamlit."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from deep_retention import config as C
from deep_retention import explain, finance, inference

COLORES = {"A": "#2463A6", "B": "#137B58", "C": "#B33E46", "V": "#986600", "D": "#596779"}
POLITICAS = {
    "retener_todos": "Todos los críticos", "umbral_fijo": "Umbral fijo",
    "selectiva": "Selectiva", "indiscriminada": "Indiscriminada",
    "sin_intervencion": "Sin intervención",
}


def configurar(titulo: str) -> None:
    """Configura un marco común para las páginas."""
    st.set_page_config(page_title=f"{titulo} · Deep Retention", page_icon="🏦", layout="wide")
    st.caption("DEEP RETENTION / UCAB")
    st.title(titulo)
    st.sidebar.caption("La decisión combina probabilidad calibrada, margen e incentivo rentable.")


def dinero(valor: float) -> str:
    """Formatea importes para la interfaz, incluyendo valores no definidos."""
    return f"${valor:,.2f}" if math.isfinite(valor) else "No definido"


def porcentaje(valor: float) -> str:
    """Formatea razones como porcentajes sin presentar ROI indefinido como cero."""
    return f"{valor:.2%}" if valor is not None and math.isfinite(valor) else "No definido"


def version_archivos() -> tuple:
    """Verifica archivos antes de consultar cachés e identifica cambios por mtime/tamaño."""
    rutas = (C.MODEL_PATH, C.PREPROCESSOR_PATH, C.CALIBRATOR_PATH, C.DATA_RAW)
    faltan = [ruta.name for ruta in rutas if not ruta.is_file()]
    if faltan:
        st.warning(
            f"Faltan archivos necesarios: {', '.join(faltan)}. "
            "Restaura el CSV y los artefactos de models/. Para generar un modelo, "
            "ejecuta `python -m deep_retention.train` desde la terminal."
        )
        st.stop()
    return tuple((str(r), r.stat().st_mtime_ns, r.stat().st_size) for r in rutas)


@st.cache_resource(show_spinner="Cargando modelo calibrado…")
def cargar_modelo(version: tuple) -> inference.Artefactos:
    """Comparte los artefactos entre páginas y sesiones; renueva la caché si cambian."""
    inference.cargar_artefactos.cache_clear()
    return inference.cargar_artefactos()


@st.cache_data(show_spinner="Calculando probabilidades de la cartera…")
def puntuar_cartera(version: tuple) -> pd.DataFrame:
    """Calcula una sola vez las probabilidades; el simulador reutiliza esta tabla."""
    cargar_modelo(version)
    df = inference.cargar_clientes()
    df["p_fuga"] = inference.predecir(df)
    return df


def cargar_cartera() -> pd.DataFrame:
    """Devuelve datos cacheados o un mensaje claro ante archivos ausentes/incompatibles."""
    version = version_archivos()
    try:
        return puntuar_cartera(version)
    except (OSError, ValueError, ImportError) as exc:
        st.error(f"No se pudieron cargar los datos o el modelo: {exc}")
        st.stop()


@st.cache_data(show_spinner=False)
def puntuar_cliente(df: pd.DataFrame, version: tuple) -> pd.Series:
    """Cachea también las consultas individuales."""
    cargar_modelo(version)
    return inference.predecir(df)


def elegir_conjunto(df: pd.DataFrame) -> pd.DataFrame:
    """Selecciona el test reproducible o la cartera exploratoria completa."""
    conjunto = st.radio("Clientes a analizar", ["Conjunto de prueba", "Cartera completa"],
                        horizontal=True)
    if conjunto == "Conjunto de prueba":
        st.caption("Evaluación histórica en clientes reservados para test.")
        return df.loc[df.es_test].copy()
    st.info("Vista exploratoria: incluye clientes usados para entrenar; no es evaluación de test.")
    return df.copy()


def mostrar_decision(cliente: pd.DataFrame) -> None:
    """Muestra riesgo, rentabilidad, incentivo y causa de salida permitida."""
    fila = finance.decidir(cliente).iloc[0]
    columnas = st.columns(3)
    columnas[0].metric("Probabilidad de fuga calibrada", porcentaje(cliente.p_fuga.iloc[0]))
    columnas[1].metric("Margen en el horizonte", dinero(fila.margen))
    columnas[2].metric("G* · mejor incentivo elegible", dinero(fila.ganancia_neta))
    st.markdown(
        f'<div style="border-left:6px solid {COLORES[fila.segmento]};padding:16px;'
        f'background:{COLORES[fila.segmento]}12"><strong>'
        f'{fila.segmento} · {fila.decision}</strong></div>', unsafe_allow_html=True,
    )
    st.write(f"Incentivo asignado: **{fila.incentivo}**")
    if fila.segmento == "C":
        causa = "Margen no positivo: retener no genera valor." if fila.margen <= 0 else (
            "Riesgo alto sin incentivo rentable dentro del catálogo."
        )
        st.warning(causa)
    st.caption("G* es la mejor ganancia potencial; puede ser positiva sin acción si p < p_min. "
               "No definido indica que no hay opción rentable por margen/elegibilidad.")
    mostrar_explicacion(cliente)


@st.cache_resource(show_spinner="Preparando explicador SHAP con fondo de train…")
def cargar_explicador(version: tuple):
    """Cachea el explicador sin mezclar fondo de train con datos del cliente."""
    explain.construir_explicador.cache_clear()
    return explain.construir_explicador()


@st.cache_resource(show_spinner="Calculando cascada de probabilidad calibrada…")
def cascada_cliente(datos: pd.DataFrame, version: tuple):
    """Cachea cascadas individuales para clientes nuevos o fuera del parquet."""
    cargar_explicador(version)
    return explain.cascada(explain.explicar_cliente(datos))


@st.cache_resource(show_spinner=False)
def cascada_precalculada(identificador: int, version: tuple, version_parquet: int):
    """Usa SHAP precalculado solo si corresponde al mismo modelo y dataset."""
    valores = pd.read_parquet(C.SHAP_PATH)
    if not (valores.firma == explain.firma_modelo()).all():
        return None
    fila = valores.loc[valores[C.ID_COL] == identificador]
    return None if fila.empty else (explain.cascada(fila.iloc[0]), float(fila.p_fuga.iloc[0]))


def mostrar_explicacion(cliente: pd.DataFrame) -> None:
    """Presenta cascada de test desde disco o permite calcularla bajo demanda."""
    version = version_archivos()
    with st.expander("Por qué esta probabilidad · SHAP"):
        st.caption("Atribuciones sobre p calibrada, no sobre dinero ni impacto causal. "
                   "One-hot se suma por variable; saldo_cero se incorpora a Balance.")
        if not C.SHAP_PATH.is_file():
            st.info("No hay explicaciones precalculadas. Puedes calcular la cascada en vivo "
                    "con el botón; el primer cálculo puede tardar.")
        if C.ID_COL in cliente and C.SHAP_PATH.is_file():
            resultado = cascada_precalculada(int(cliente[C.ID_COL].iloc[0]), version,
                                             C.SHAP_PATH.stat().st_mtime_ns)
            if resultado is not None and abs(resultado[1] - cliente.p_fuga.iloc[0]) <= (
                C.SHAP_TOLERANCIA
            ):
                st.pyplot(resultado[0], clear_figure=False)
                return
        etiqueta = str(cliente[C.ID_COL].iloc[0]) if C.ID_COL in cliente else "nuevo"
        if st.button("Ver cascada SHAP", key=f"shap_{etiqueta}"):
            # Ni target ni Complain llegan al explicador.
            columnas = [col for col in C.FEATURE_COLS if col != "saldo_cero"]
            fig = cascada_cliente(cliente[columnas], version)
            st.pyplot(fig, clear_figure=False)


def mostrar_kpis(k: dict) -> None:
    """Presenta los indicadores financieros de una cartera."""
    valores = [
        ("Capital en riesgo crítico", dinero(k["capital_riesgo_critico"])),
        ("Capital rescatable", dinero(k["capital_rescatable"])),
        ("Inversión", dinero(k["inversion"])),
        ("Beneficio neto esperado", dinero(k["retorno_esperado"] - k["inversion"])),
        ("ROI esperado", porcentaje(k["roi"])),
        ("Ahorro por no retener", dinero(k["ahorro_por_no_retener"])),
    ]
    for inicio in (0, 3):
        for col, (nombre, valor) in zip(st.columns(3), valores[inicio:inicio + 3], strict=True):
            col.metric(nombre, valor)


def mostrar_causas_c(k: dict) -> None:
    """Desglosa las dos causas disjuntas del segmento C."""
    st.subheader("Salida permitida · dos causas")
    st.caption(f"{k['clientes_segmento_c']} clientes · capital {dinero(k['capital_segmento_c'])}")
    st.dataframe(pd.DataFrame({
        "Causa": ["Margen no positivo", "Riesgo alto sin incentivo rentable"],
        "Clientes": [k["clientes_c_margen_no_positivo"], k["clientes_c_sin_incentivo_rentable"]],
        "Capital ($)": [k["capital_c_margen_no_positivo"], k["capital_c_sin_incentivo_rentable"]],
    }), hide_index=True, width="stretch")


def tabla_politicas(tabla: pd.DataFrame) -> None:
    """Presenta las políticas con nombres legibles y ROI en porcentaje."""
    copia = tabla.copy()
    copia.index = copia.index.map(POLITICAS)
    for col in copia.columns:
        if col.startswith("roi"):
            copia[col] = copia[col].map(porcentaje)
    st.dataframe(copia, width="stretch")
