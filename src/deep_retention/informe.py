"""Informe ejecutivo reproducible desde JSON/figuras, sin inferir ni entrenar.

Ejecutar después de evaluate, diagnostico y explain: python -m deep_retention.informe.
"""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from . import config as C
from .formato import formato

NOMBRES = {
    "sin_intervencion": "Sin intervención",
    "retener_todos": "Todos los críticos",
    "umbral_fijo": "Umbral fijo",
    "selectiva": "Selectiva",
    "indiscriminada": "Indiscriminada",
}


def cargar_fuentes() -> dict:
    """Lee resultados persistidos; ninguna cifra de rendimiento se codifica en el informe."""
    rutas = {
        "metricas": C.METRICS_PATH,
        "politicas": C.POLICIES_PATH,
        "shap": C.SHAP_GLOBAL_PATH,
        "sesgo": C.SESGO_PATH,
        "evidencia": C.EVIDENCIA_PATH,
        "robustez": C.ROBUSTEZ_PATH,
    }
    fuentes = {}
    for nombre, ruta in rutas.items():
        if not ruta.is_file():
            raise FileNotFoundError(f"Falta {ruta.name}; ejecuta evaluate, diagnostico y explain.")
        fuentes[nombre] = json.loads(ruta.read_text(encoding="utf-8"))
    return fuentes


def generar_informe(
    fuentes: dict,
    destino: Path = C.INFORME_PATH,
    figuras: Path = C.FIGURES_DIR,
) -> None:
    """Produce hasta ocho páginas con cinco secciones gerenciales y un anexo técnico.

    Todas las cifras se derivan de fuentes o config. Tablas usan párrafos con ajuste
    de línea; las figuras conservan proporción. Falla ante fuentes/figuras incompletas.
    """
    m, p, s, sesgo, ev = (
        fuentes[k] for k in ("metricas", "politicas", "shap", "sesgo", "evidencia")
    )
    if {fila["politica"] for fila in p["politicas"]} != set(NOMBRES):
        raise ValueError("El informe requiere las cinco políticas.")
    activos = {fila["politica"]: fila for fila in p["politicas"]}
    selectiva, indiscriminada = activos["selectiva"], activos["indiscriminada"]
    k = p["kpis_selectiva"]
    red, logistica = m["red_calibrada"], m["regresion_logistica"]
    estilos = getSampleStyleSheet()
    estilos.add(
        ParagraphStyle(
            "Texto",
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            spaceAfter=9,
            textColor=colors.HexColor("#25364A"),
        )
    )
    estilos.add(
        ParagraphStyle(
            "Celda",
            parent=estilos["Texto"],
            fontSize=8,
            leading=10,
            spaceAfter=0,
            alignment=TA_LEFT,
        )
    )
    estilos.add(ParagraphStyle("Nota", parent=estilos["Texto"], fontSize=8, leading=11))
    historia = []
    ancho = A4[0] - 3.2 * cm

    def parrafo(texto, estilo="Texto"):
        historia.append(Paragraph(texto, estilos[estilo]))

    def titulo(texto):
        parrafo(texto, "Heading1")
        historia.append(Spacer(1, 6))

    def dinero(x):
        return formato(x, tipo="dinero")

    def porcentaje(x):
        return formato(x, tipo="porcentaje")

    def tabla(cabeceras, filas, proporciones=None):
        datos = [
            [Paragraph(escape(str(c)), estilos["Celda"]) for c in fila]
            for fila in [cabeceras, *filas]
        ]
        pesos = proporciones or [1] * len(cabeceras)
        t = Table(datos, colWidths=[ancho * x / sum(pesos) for x in pesos], repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE8F2")),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.white, colors.HexColor("#F3F6F9")],
                    ),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#A6BED4")),
                ]
            )
        )
        historia.extend([t, Spacer(1, 12)])

    def imagen(nombre, alto_max=8 * cm):
        ruta = figuras / nombre
        if not ruta.is_file():
            raise FileNotFoundError(f"Falta la figura {nombre}")
        img = Image(str(ruta))
        factor = min(ancho / img.imageWidth, alto_max / img.imageHeight)
        img.drawWidth, img.drawHeight = img.imageWidth * factor, img.imageHeight * factor
        historia.extend([img, Spacer(1, 8)])

    titulo("Deep Retention")
    parrafo("Informe ejecutivo | Retención selectiva de clientes bancarios", "Heading2")
    titulo("1. Resumen de Impacto Financiero y Retorno")
    parrafo(
        f"<b>{dinero(selectiva['beneficio_retrospectivo'])}</b> de beneficio retrospectivo "
        f"estimado en {formato(p['filas_test'], 0)} clientes de test, frente a "
        f"{dinero(indiscriminada['beneficio_retrospectivo'])} al intervenir a todos. "
        f"La ventaja es {dinero(p['ventaja_selectiva_vs_indiscriminada']['retrospectiva'])}."
    )
    tabla(
        ["Indicador en test", "Resultado"],
        [
            ["Volumen total de clientes analizados", formato(p["filas_test"], 0)],
            ["Capital en riesgo crítico", dinero(k["capital_riesgo_critico"])],
            ["Capital rescatable estimado", dinero(k["capital_rescatable"])],
            [
                "Clientes intervenidos / inversión",
                f"{selectiva['clientes_intervenidos']} / " + dinero(selectiva["inversion"]),
            ],
            [
                "Beneficio neto esperado / ROI esperado",
                dinero(selectiva["beneficio_esperado"])
                + " / "
                + porcentaje(selectiva["roi_esperado"]),
            ],
            ["ROI retrospectivo", porcentaje(selectiva["roi_retrospectivo"])],
            ["Ahorro por no retener margen no positivo", dinero(k["ahorro_por_no_retener"])],
        ],
        [2, 2],
    )
    parrafo(
        "<b>Lectura correcta:</b> el retrospectivo sustituye la probabilidad por el abandono "
        "real, pero mantiene efectividades supuestas. No es impacto causal observado, dinero "
        "cobrado ni un experimento de campañas. La comparación reserva test para medir; "
        "no se eligieron clientes usando su salida real."
    )
    tabla(
        ["Política", "Inversión", "Neto retrospectivo", "ROI medio", "ROI marginal"],
        [
            [
                NOMBRES[f["politica"]],
                dinero(f["inversion"]),
                dinero(f["beneficio_retrospectivo"]),
                porcentaje(f["roi_retrospectivo"]),
                porcentaje(f["roi_marginal_retrospectivo"]),
            ]
            for f in p["politicas"]
        ],
        [1.5, 1, 1.25, 1, 1],
    )

    historia.append(PageBreak())
    titulo("1. Impacto financiero | presupuesto y curva")
    parrafo(
        f"Bajo el mismo límite de {dinero(ev['presupuesto_comun'])}, cada política conserva "
        "sus candidatos y toma un prefijo por G* esperado. Incentivos indivisibles pueden "
        "dejar presupuesto sin usar: un mismo techo no significa gasto idéntico."
    )
    tabla(
        ["Política", "Intervenidos", "Gasto efectivo", "Neto esperado", "Neto retrospectivo"],
        [
            [
                NOMBRES[f["politica"]],
                f["clientes_intervenidos"],
                dinero(f["inversion"]),
                dinero(f["beneficio_esperado"]),
                dinero(f["beneficio_retrospectivo"]),
            ]
            for f in ev["igual_presupuesto"]
        ],
        [1.4, 1, 1.2, 1.2, 1.2],
    )
    imagen("curva_ganancia_informe.png", 9 * cm)
    parrafo(
        "El pico retrospectivo es descriptivo, no una regla elegida con test. La priorización "
        "por G* no resuelve una mochila óptima bajo costos heterogéneos. El costo de tratar a "
        "quien se queda hace caer el beneficio de las campañas indiscriminadas."
    )
    parrafo(
        "El ROI marginal es el incremento de beneficio neto dividido por el incremento de "
        "inversión respecto de la fila anterior, ordenada por gasto. Puede ser positivo aunque "
        "baje el ROI promedio: se gana dinero adicional con menor rendimiento que el promedio "
        "anterior. G* positivo busca beneficio neto sin techo presupuestario, no maximizar "
        "el cociente medio. Las políticas no son necesariamente conjuntos anidados."
    )

    historia.append(PageBreak())
    titulo("2. Arquitectura de la Solución y Diagnóstico de Fuga")
    parrafo(
        f"Dataset: {formato(ev['clientes_dataset'], 0)} clientes; "
        f"abandono {porcentaje(ev['tasa_fuga'])}. "
        f"<b>Fuga de datos:</b> {formato(ev['quejosos_salidos'], 0)} "
        f"de {formato(ev['quejosos'], 0)} clientes con "
        "Complain abandonaron. Esa información acompaña la salida y no es una señal previa "
        "fiable. Complain se excluye del modelo; no se usa para explicar clientes."
    )
    tabla(
        ["Modelo", "ROC-AUC", "PR-AUC (AP)", "Brier", "ECE"],
        [
            [
                nombre,
                *[
                    f"{formato(m[clave][metrica], 3)}"
                    for metrica in ("roc_auc", "pr_auc", "brier", "ece")
                ],
            ]
            for nombre, clave in [
                ("Red cruda", "red"),
                ("Red calibrada", "red_calibrada"),
                ("Regresión logística", "regresion_logistica"),
                ("HistGradientBoosting", "hist_gradient_boosting"),
            ]
        ],
        [1.6, 1, 1, 1, 1],
    )
    parrafo(
        f"La ventaja de la red frente a logística en ROC-AUC es pequeña: "
        f"{formato(red['roc_auc'], 3)} frente a {formato(logistica['roc_auc'], 3)} "
        f"(diferencia {formato(red['roc_auc'] - logistica['roc_auc'], 3)}). "
        f"El argumento más sólido es PR-AUC: {formato(red['pr_auc'], 3)} frente a "
        f"{formato(logistica['pr_auc'], 3)}, mejora relativa "
        f"{formato(red['pr_auc'] / logistica['pr_auc'] - 1, 1, 'porcentaje')}. "
        "La logística tiene mejor ECE."
    )
    parrafo(
        "NumOfProducts se codifica one-hot: permite que la logística represente un efecto "
        "no monótono por número de productos, en lugar de imponer una sola pendiente. "
        "Por eso la base vigente es más fuerte que la comparación preliminar con productos "
        "numéricos. No se reentrenaron bases para fabricar una nueva ablación en este informe."
    )
    parrafo(
        "Tasas observadas de abandono por número de productos en el CSV: "
        + "; ".join(
            f"{numero}: {formato(tasa, 1, 'porcentaje')}"
            for numero, tasa in ev["productos_eda"].items()
        )
        + ". La forma no monótona explica la elección de una columna por categoría."
    )
    parrafo(
        f"<b>Calibración obligatoria antes de multiplicar dinero:</b> ECE pasa de "
        f"{formato(m['red']['ece'], 3)} a {formato(red['ece'], 3)}. "
        "Platt se ajustó en validación, no en test."
    )
    imagen("fiabilidad.png", 6.5 * cm)

    historia.append(PageBreak())
    titulo("2. Diagnóstico | factores que explica el modelo")
    parrafo(
        "Los factores principales medidos son <b>" + ", ".join(s["top_3"]) + "</b>. "
        f"Ranking sobre {s['clientes_global']} clientes de test elegidos al azar con semilla "
        f"{s['semilla']}; no por su abandono real. SHAP explica probabilidad calibrada, "
        "no la ganancia financiera ni causas del abandono."
    )
    imagen("shap_beeswarm.png", 7.2 * cm)
    imagen("shap_importancia.png", 6.2 * cm)
    estabilidad = s.get("comparacion_permutaciones")
    if estabilidad:
        parrafo(
            f"Al subir de {estabilidad['anteriores']} a {s['permutaciones']} permutaciones, "
            + ("el top 3 se mantiene." if estabilidad["top_3_mantenido"] else
               "el top 3 cambió; se reporta el nuevo ranking."), "Nota",
        )
    contraste = s["eda_contraste"]
    parrafo(
        "Contraste con el EDA: "
        + "; ".join(
            f"{variable}, puesto {datos['posicion']}, atribución media del grupo "
            f"{formato(datos['media_shap_grupo'], 3)}"
            for variable, datos in contraste.items()
        )
        + ". Grupos: productos altos; edad sobre la mediana; Alemania; inactivos.",
        "Nota",
    )
    parrafo(
        "Los signos observados y los puestos se reportan tal como salen. No todas las señales "
        "del EDA tienen que estar entre las principales. Los colores de categorías representan "
        "códigos arbitrarios: Geography France/Germany/Spain; Gender Female/Male. "
        "No implican un orden económico.",
        "Nota",
    )

    historia.append(PageBreak())
    titulo("3. Matriz de Decisión Comercial y Rentabilidad")
    parrafo(
        "Regla: <b>G = p calibrada × efectividad × margen − costo</b>. Se elige el mejor "
        f"incentivo elegible y se interviene con G* positivo "
        f"y p ≥ {formato(p['reglas']['p_min'], 0, 'porcentaje')}."
    )
    parrafo(
        "Columnas de la plantilla del enunciado, con rangos y totales observados en test. "
        "Se añade V según la regla vigente: la franja intermedia también puede intervenir "
        "con G* positivo."
    )
    tabla(
        [
            "Segmento",
            "Probabilidad red",
            "Valor patrimonial",
            "Decisión",
            "Incentivo asignado",
            "Costo ($)",
            "Margen proyectado (retorno neto)",
            "Clientes",
        ],
        [
            [
                f["segmento"],
                porcentaje(f["prob_min"]) + " a " + porcentaje(f["prob_max"]),
                dinero(f["saldo_min"]) + " a " + dinero(f["saldo_max"])
                if f["saldo_min"] is not None
                else "Sin clientes",
                f["decision"],
                f["incentivo"],
                dinero(f["costo"]),
                dinero(f["retorno_neto"]),
                formato(f["clientes"], 0),
            ]
            for f in ev["matriz_segmentos"]
        ],
        [0.75, 0.9, 1.0, 1.15, 1.3, 0.85, 1.0, 0.75],
    )
    parrafo(
        "Costo y retorno neto son totales por segmento. Retorno neto = suma de p·e·M−c "
        "solo en intervenidos; cero donde no hay acción. No confundirlo con Balance.",
        "Nota",
    )
    sup = p["margen"]
    parrafo(
        "<b>Supuestos, no datos observados:</b> margen anual = "
        f"{formato(sup['spread'], 1, 'porcentaje')} del saldo "
        f"+ {dinero(sup['fee_per_product'])} por producto "
        f"+ {dinero(sup['card_income'])} si hay "
        f"tarjeta − {dinero(sup['service_cost'])} de servicio. Horizonte: "
        f"{formato(sup['horizon_years'], 0)} año. No hay margen real por cliente en el CSV."
    )
    tabla(
        ["Incentivo", "Costo", "Efectividad supuesta", "Saldo elegible"],
        [
            [
                inc["nombre"],
                dinero(inc["costo"]),
                porcentaje(inc["efectividad"]),
                f"Desde {dinero(inc['saldo_min'])}"
                + (
                    f" hasta menos de {dinero(inc['saldo_max'])}"
                    if inc["saldo_max"] is not None
                    else ""
                ),
            ]
            for inc in p["catalogo"]
        ],
        [2, 1, 1.1, 1.6],
    )
    c = ev["segmento_c_verificado"]
    parrafo(
        f"<b>Capital del segmento C verificado con los datos:</b> {c['clientes']} clientes; "
        f"{c['clientes_saldo_cero']} tienen saldo cero; mínimo {dinero(c['saldo_min'])}, "
        f"máximo {dinero(c['saldo_max'])}, suma {dinero(c['saldo_total'])}. "
        f"{k['clientes_c_margen_no_positivo']} caen por margen no positivo y "
        f"{k['clientes_c_sin_incentivo_rentable']} por riesgo alto sin incentivo rentable. "
        "Saldo cero no significa margen cero: productos y tarjeta aportan ingresos supuestos."
    )
    parrafo(
        f"El ahorro por no retener margen no positivo es {dinero(k['ahorro_por_no_retener'])}. "
        f"La diferencia de gasto frente a críticos es {dinero(k['diferencia_vs_criticos'])}: "
        "es una diferencia, no un ahorro."
    )

    historia.append(PageBreak())
    titulo("4. Operación de la Aplicación en Sucursales")
    for texto in [
        "Consultar CustomerId o registrar un cliente nuevo validado. Confirmar que saldo, "
        "productos, tarjeta y actividad están actualizados antes de interpretar el resultado.",
        "Leer p calibrada, margen, G*, segmento e incentivo. Revisar la cascada SHAP para "
        "entender qué variables aumentan o reducen la probabilidad; no tratarlas como causas.",
        "Si hay salida permitida, identificar la causa: margen no positivo o riesgo crítico "
        "sin incentivo rentable. No gastar por presión comercial sobre una recomendación "
        "no rentable.",
        "Si hay intervención, confirmar elegibilidad y costo aprobado, aplicar el incentivo "
        "y registrar aceptación, costo real, contacto y permanencia. SHAP no autoriza una acción.",
        "En Cartera, revisar políticas y presupuesto antes de asignar campañas. Usar Simulador "
        "para sensibilidad, sin modificar valores base ni prometer rescates observados.",
    ]:
        parrafo("• " + texto)
    parrafo(
        f"<b>Mantenimiento propuesto:</b> revisar datos y reentrenar cada "
        f"{C.REENTRENAMIENTO_MESES} meses, o si ECE supera {formato(C.ECE_REENTRENAMIENTO, 2)} "
        "en nuevas cohortes con resultados disponibles. Vigilar drift, calidad, calibración, "
        "tasas por grupo y costos reales. Reentrenar fuera de la app: nuevo split temporal, "
        "calibración separada, comparación con base vigente y aprobación antes de reemplazar "
        "artefactos. Este hito no reentrenó ni alteró los modelos."
    )
    titulo("5. Conclusiones y Próximos Pasos")
    parrafo(
        "Recomendamos un piloto controlado antes del despliegue general. Primero validar con "
        "negocio los márgenes, costos y efectividades; después asignar aleatoriamente una "
        "campaña y un grupo de control comparable, medir costos y retención incremental, y "
        "revisar resultados con gerencia antes de ampliar cobertura. El calendario debe "
        "acordarse con sucursales; no se presume una fecha de despliegue aprobada."
    )
    parrafo(
        "La selectiva mejora el beneficio estimado bajo los supuestos vigentes. La red no "
        "supera ampliamente a logística en ROC. La calibración y la regla de rentabilidad "
        "son necesarias para evitar gasto basado en probabilidades infladas. Falta evidencia "
        "causal de efectividad, validación temporal y evaluación de incertidumbre antes de "
        "interpretar estas cifras como retornos realizables."
    )

    historia.append(PageBreak())
    titulo("Anexo técnico | reproducibilidad y sesgo")
    ent = m["entrenamiento"]
    parrafo(
        f"MLP: {ent['n_entradas']} entradas; capas "
        + " / ".join(map(str, C.MLP["capas"]))
        + "; ReLU, BatchNorm, Dropout y salida sigmoide. Adam; pesos de clase. "
        f"Semilla {ent['semilla']}; split train/val/test "
        + " / ".join(formato(v, 0) for v in ent["filas"].values())
        + ". "
        f"EarlyStopping: {ent['epocas']} épocas ejecutadas; mejor época "
        f"{ent['mejor_epoca']}. Preprocesador solo train; Platt solo validación."
    )
    parrafo(
        f"SHAP PermutationExplainer: fondo k-means de {s['fondo_train']} centroides solo "
        f"train, integración uniforme de centroides, {s['permutaciones']} permutaciones "
        "bidireccionales por cliente. Las columnas one-hot se suman después de explicar; "
        "saldo_cero se suma a Balance. Algunas máscaras pueden representar combinaciones "
        f"no observadas. Error aditivo máximo {formato(s['error_aditividad_max'], 11)}. "
        "Magnitud no implica causalidad; el resultado depende del fondo y del muestreo."
    )
    parrafo("<b>Comparación con/sin Gender:</b> " + sesgo["metodo_sin_gender"])
    tabla(
        ["Entrada", "ROC-AUC", "PR-AUC", "ECE"],
        [
            [
                nombre,
                f"{formato(sesgo[clave]['roc_auc'], 3)}",
                f"{formato(sesgo[clave]['pr_auc'], 3)}",
                f"{formato(sesgo[clave]['ece'], 3)}",
            ]
            for nombre, clave in [
                ("Con Gender", "con_gender"),
                ("Gender marginalizado", "sin_gender"),
            ]
        ],
    )
    filas = []
    for columna, grupos in sesgo["grupos"].items():
        for con, sin in zip(grupos["con_gender"], grupos["sin_gender"], strict=True):
            filas.append(
                [
                    columna,
                    con["grupo"],
                    con["clientes"],
                    "ND" if con["roc_auc"] is None else f"{formato(con['roc_auc'], 3)}",
                    "ND" if sin["roc_auc"] is None else f"{formato(sin['roc_auc'], 3)}",
                ]
            )
    tabla(["Variable", "Grupo", "Clientes", "AUC con Gender", "AUC neutralizado"], filas)
    parrafo(
        "AUC por grupo no demuestra equidad ni mide todas las formas de sesgo; tamaños y "
        "prevalencias difieren y aquí no se estiman intervalos de confianza. Retirar la señal "
        "directa de Gender no elimina proxies ni sustituye una ablación reentrenada.",
        "Nota",
    )
    parrafo(
        "Fuentes: models/metricas.json; reports/politicas_test.json; shap_global.json; "
        "sesgo.json; evidencia_informe.json y figuras de reports/figures. Regeneración: "
        "python -m deep_retention.evaluate; python -m deep_retention.diagnostico; "
        "python -m deep_retention.explain; python -m deep_retention.informe.",
        "Nota",
    )

    historia.append(PageBreak())
    titulo("Anexo | incertidumbre y sensibilidad")
    robustez = fuentes["robustez"]
    boot = robustez["bootstrap"]
    parrafo(
        f"Bootstrap pareado: {formato(boot['replicas'], 0)} remuestreos de clientes de test, "
        f"semilla {boot['semilla']}, IC {porcentaje(boot['confianza'])} percentil. "
        "Modelos y políticas congelados; no cubre incertidumbre de entrenamiento "
        "ni de efectividades."
    )

    def intervalo(nombre, tipo="numero"):
        ic = boot["intervalos"][nombre]
        return (
            formato(ic["inferior"], 6 if tipo == "numero" else 2, tipo)
            + " a "
            + (formato(ic["superior"], 6 if tipo == "numero" else 2, tipo))
        )

    for metrica in ("roc_auc", "pr_auc"):
        ic = boot["intervalos"]["diferencia_" + metrica]
        parrafo(
            f"Diferencia pareada red − logística ({metrica}): "
            f"{intervalo('diferencia_' + metrica)}. "
            + (
                "El IC incluye 0: no se establece ventaja con este test."
                if ic["incluye_cero"]
                else "El IC no incluye 0."
            )
        )
    tabla(
        ["Política / diferencia", "IC beneficio retrospectivo", "IC ROI retrospectivo"],
        [
            [NOMBRES[n], intervalo(n + "_beneficio", "dinero"), intervalo(n + "_roi", "porcentaje")]
            for n in NOMBRES
        ]
        + [
            ["Selectiva − " + NOMBRES[n], intervalo("selectiva_menos_" + n, "dinero"),
             intervalo("selectiva_menos_" + n + "_roi", "porcentaje")]
            for n in ("retener_todos", "indiscriminada")
        ],
        [1.2, 1.7, 1.6],
    )
    parrafo(
        "Sensibilidad: beneficio retrospectivo / ROI. Factores simultáneos para todas las "
        "efectividades; también costos escalados. Se recalculan decisiones sin inferir."
    )
    escenarios = robustez["sensibilidad"]["escenarios"]
    filas_sens = []
    for costo in C.SENSIBILIDAD_COSTO:
        for efect in C.SENSIBILIDAD_EFECTIVIDAD:
            escenario = {
                f["politica"]: f
                for f in escenarios
                if f["factor_costo"] == costo and f["factor_efectividad"] == efect
            }
            filas_sens.append(
                [formato(costo), formato(efect)]
                + [
                    dinero(escenario[n]["beneficio_retrospectivo"])
                    + " / "
                    + porcentaje(escenario[n]["roi_retrospectivo"])
                    for n in ("selectiva", "retener_todos", "indiscriminada")
                ]
            )
    tabla(
        ["Factor costo", "Factor efectividad", "Selectiva", "Críticos", "Indiscriminada"],
        filas_sens,
        [0.7, 0.8, 1.5, 1.5, 1.5],
    )
    for umbral in robustez["sensibilidad"]["umbrales"]:
        factores = umbral["factores_sin_ventaja"]
        parrafo(
            f"Costos × {formato(umbral['factor_costo'])}: "
            + (
                "selectiva no supera a indiscriminada con efectividad × "
                + ", ".join(formato(x) for x in factores)
                if factores
                else "selectiva mantiene ventaja en todos los factores probados."
            )
            + " No se extrapola un punto de ruptura fuera de la rejilla.",
            "Nota",
        )

    def pie(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#596779"))
        canvas.drawString(1.6 * cm, 1.0 * cm, "UCAB | Deep Retention | Estimaciones bajo supuestos")
        canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"{doc.page}")

    destino.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(
        str(destino),
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.5 * cm,
        title="Deep Retention",
        author="Proyecto IA - UCAB",
    ).build(
        historia,
        onFirstPage=pie,
        onLaterPages=pie,
    )


def main() -> None:
    """Genera el PDF ejecutivo leyendo solo resultados persistidos y figuras."""
    generar_informe(cargar_fuentes())
    print(C.INFORME_PATH)


if __name__ == "__main__":
    main()
