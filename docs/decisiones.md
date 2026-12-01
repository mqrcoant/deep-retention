# Registro de decisiones (ADR)

Formato: contexto → decisión → consecuencias. Una decisión nueva no borra la anterior: la marca
como «Reemplazada por ADR‑NNN».

---

## ADR‑001 · Dataset · 2026‑11‑28 · Aceptada
**Contexto.** El enunciado no fija el dataset. El equipo cuenta con `Customer-Churn-Records.csv`
(10.000 clientes, 18 columnas): es «Churn Modelling» más `Complain`, `Satisfaction Score`,
`Card Type` y `Point Earned`.
**Decisión.** Usar ese archivo, guardado sin cambios en `data/raw/`.
**Consecuencias.** No hay margen por cliente; se modela con supuestos (ADR‑006).

## ADR‑002 · Excluir `Complain` · 2026‑11‑28 · Aceptada
**Contexto.** 2.034 de 2.044 clientes con queja abandonaron; solo 4 de los 2.038 que abandonaron
no se quejaron. Con la columna, la regresión logística pasa de ROC‑AUC 0,76 a 0,999. La queja se
registra durante la salida y no estaría disponible antes de ella en producción.
**Decisión.** Excluirla de la matriz del modelo. `data.matriz_modelo()` lo garantiza y
`tests/test_data.py` lo verifica.
**Consecuencias.** Las métricas son realistas. El informe lo presenta como hallazgo de calidad de datos.

## ADR‑003 · Columnas sin señal · 2026‑11‑28 · Aceptada
**Contexto.** `Satisfaction Score` (fuga del 19,6 % al 21,8 % por nivel), `Card Type`
(19,3 %–21,8 %) y `Point Earned` (correlación −0,005) no separan las clases.
**Decisión.** Dejarlas fuera del modelo por defecto y documentar una ablación en el notebook.
**Consecuencias.** Red más simple (17 entradas). Pueden mostrarse como contexto en el buscador.

## ADR‑004 · `NumOfProducts` categórica · 2026‑11‑28 · Aceptada
**Contexto.** Fuga por nº de productos: 27,7 % / 7,6 % / 82,7 % / 100 %. No es monótona.
**Decisión.** Codificarla con OneHotEncoder (4 columnas).
**Consecuencias.** Ayuda a la línea base lineal y hace más legible el SHAP agregado.

## ADR‑005 · Pila técnica · 2026‑11‑28 · Aceptada
**Decisión.** TensorFlow/Keras (soporte nativo de `class_weight`, `EarlyStopping` y `.keras`),
calibración de Platt sobre val, SHAP `PermutationExplainer`, Streamlit multipágina y Plotly.
**Consecuencias.** `finance.py` no depende de TensorFlow; el simulador no vuelve a ejecutar la red.

## ADR‑006 · Regla de decisión y segmentos · 2026‑11‑28 · Aceptada
**Contexto.** El enunciado exige `G = p·e·M − c > 0` y prohíbe el umbral de 0,5. Su matriz deja
sin definir la franja 0,30 ≤ p < 0,65.
**Decisión.** Evaluar Gᵢ para cada incentivo elegible, elegir el argmax y actuar si G\* > 0 y
p ≥ p_mín (0,30). Si no se actúa: M ≤ 0 o p ≥ 0,65 → C (Salida Permitida); p < 0,30 → D
(Estable); en otro caso → V (Vigilancia). VIP desde saldo ≥ $150.000 (≈ p90). La v1 usaba
$100.000, que con mediana de $97.199 convertía al 48 % de la cartera en «patrimonial».
**Consecuencias.** Pruebas con los 5 ejemplos en `tests/test_finance.py`.

## ADR‑007 · Contrato de inferencia y métricas · 2026‑11‑29 · Aceptada
**Contexto.** El Hito 1 necesita el mismo logit durante calibración e inferencia, métricas
serializables y un contrato de entrada para clientes nuevos que no permita categorías desconocidas
silenciosas del OneHotEncoder.
**Decisión.** Compartir `inference.transformar_logit()` con recorte por epsilon de float64 para
admitir probabilidades exactamente 0 y 1. Cargar los tres artefactos con caché y Keras diferido;
la inferencia nunca ajusta modelos y entrega exclusivamente probabilidades calibradas.
Validar campos requeridos, números finitos no negativos, edad y puntaje positivos, enteros en
edad/puntaje/antigüedad/productos y categorías del dataset (incluidos productos 1–4 y binarias
0/1), centralizadas en `config.py`. No imponer máximos numéricos adicionales. Derivar siempre
`saldo_cero` de `Balance`, ignorando ID, target y columnas de contexto.
Reportar PR-AUC mediante average precision de scikit-learn y ECE con 10 bins de igual ancho,
incluyendo p=1 en el último bin. Exigir ambas clases para ROC-AUC y rechazar entradas inválidas.
**Consecuencias.** Las predicciones conservan el índice, incluso con IDs repetidos; los errores
son legibles para formularios. `metricas.json` incluye la definición de PR-AUC y metadatos del
entrenamiento. Tras reentrenar en otro proceso, reiniciar la app o ejecutar
`cargar_artefactos.cache_clear()` para renovar la caché. No cambian los supuestos financieros.

## ADR‑008 · Evaluación de políticas y curva de ganancia · 2026‑11‑29 · Aceptada
**Contexto.** La propuesta §10 pide comparar políticas usando el abandono real de test.
El CSV no contiene campañas ni rescates observados; solo se conocen Exited y las
efectividades financieras supuestas. «Retener a todos» se refiere a los críticos.
**Decisión.** Evaluar las mismas 1.500 filas de test con el modelo y calibrador guardados.
Las bases intervienen con p ≥ p_high (todos los críticos) o p ≥ UMBRAL_BASE (0,5, únicamente
comparación). Asignan el primer incentivo elegible por saldo del catálogo en su orden
VIP → exoneración → bonificación, coherente con el costo base de `kpis_cartera()`, sin
filtrar por margen o ganancia. Sin incentivo elegible no se paga. Selectiva usa `decidir()`.
Calcular por separado Σ(p·e·M−c) y Σ(Exited·e·M−c) sobre intervenciones; no actuar aporta cero.
Reportar inversión, retornos, beneficios netos y ROI (indefinido sin inversión).
Las curvas incluyen el origen y un paso por intervención, ordenando por G* esperado de
`decidir()`, con empates estables; clientes con M ≤ 0 y sin G* quedan al final de las bases.
El eje horizontal es el porcentaje de toda la cartera intervenida. Mostrar también el
resultado retrospectivo acumulado: puede bajar cuando se paga por un cliente que se quedó.
Ni Exited ni el pico retrospectivo intervienen en selección, orden o ajuste de reglas.
Guardar JSON, CSV y PNG con `python -m deep_retention.evaluate`, sin reentrenar.
**Consecuencias.** La selectiva supera a todos los críticos en beneficio neto esperado y
retrospectivo en este test con los supuestos originales; invierte más y su ROI es menor
que el de todos los críticos. No se garantiza ganar en cualquier cartera ni se afirma
un efecto causal demostrado. La comparación no supone presupuesto idéntico entre políticas.
`ahorro_salida_permitida` compara costos contra críticos y puede ser negativo, aunque el
beneficio aumente. Los supuestos financieros originales permanecen vigentes.

## ADR‑009 · Correcciones de comparación de políticas (Hito 2.1) · 2026‑11‑29 · Aceptada
**Contexto.** La base de críticos no representa intervenir a toda la cartera y la antigua
etiqueta de ahorro podía ser negativa. Se necesita un cero verdadero, causas del segmento C
y ROI marginal para explicar por qué puede convenir aumentar inversión aunque baje el ROI medio.
**Decisión.** Ampliar ADR‑008 a cinco políticas: indiscriminada aplica el primer incentivo
elegible a todas las filas, sin filtrar por riesgo ni margen; sin intervención aporta cero.
Compartir `incentivo_por_saldo()` entre las bases y los KPIs para mantener la misma prioridad
y no pagar si no existe incentivo elegible. Reemplazar `ahorro_salida_permitida` por
`ahorro_por_no_retener` (costos indiscriminados en M ≤ 0); conservar la antigua comparación
de gasto como `diferencia_vs_criticos`, que puede ser negativa y no es un ahorro.
Desglosar C en M ≤ 0 y, sin solapamiento, M > 0 con riesgo crítico sin intervención rentable,
con clientes y Balance de cada causa y del total. Publicar estos KPIs en el JSON de test.
Ordenar la comparación por inversión creciente, estable ante empates. Añadir política anterior,
delta de inversión y ROI marginal esperado y retrospectivo: delta beneficio neto / delta inversión.
ROI promedio sin gasto y marginal sin incremento de gasto son None en Python y null en JSON.
**Consecuencias.** No se usa Exited para seleccionar u ordenar clientes, solo para medir
beneficio retrospectivo. Los marginales comparan políticas completas, no necesariamente
carteras anidadas. Un marginal positivo menor que el promedio reduce el ROI medio pero aumenta
el neto, compatible con G > 0 sin restricción presupuestaria; no se presume marginal positivo
en todas las transiciones. Se preservan el modelo, las efectividades y todos los umbrales.
En test: ahorro por no retener $7.950, segmento C 187 = 159 por margen + 28 por riesgo,
capital $0 en ambas causas, y ventaja retrospectiva selectiva frente a indiscriminada $80.078,90.

## ADR‑010 · App, caché y comparación con presupuesto · 2026‑11‑29 · Aceptada
**Contexto.** El Hito 3 necesita tres vistas operativas, simulación instantánea y una comparación
de políticas con techo común de inversión, además de la comparación sin restricción del Hito 2.1.
**Decisión.** La app consume config, inference y finance/evaluate; nunca importa train. Exponer
en inference la cartera validada con la marca es_test derivada del split original. Cartera y
Simulador muestran test por defecto y permiten cartera completa solo como exploración.
Compartir modelo con st.cache_resource y probabilidades con st.cache_data, invalidando por
mtime/tamaño de archivos; comprobar archivos ausentes antes de consultar caché.
El formulario usa validar_cliente y predicciones individuales cacheadas. El simulador construye
un FinanceConfig nuevo conservando horizonte, elegibilidad y bandas de riesgo; sliders no vuelven
a inferir. Rangos UI en config; p_min no supera p_high, para preservar las dos causas del segmento C.
Para presupuesto, aplicar a cada política el mismo límite: ordenar intervenciones por G*, con
empates estables, y tomar el prefijo que cabe sin dividir ni saltar clientes. Mostrar gasto real
y presupuesto no utilizado. No usar Exited para seleccionar ni ordenar. La comparación de
beneficios retrospectivos continúa bajo efectividades supuestas.
**Consecuencias.** Un mismo techo puede producir gastos distintos por indivisibilidad de
incentivos o falta de candidatos; la interfaz lo explica. El recorte por G* es una regla de
prioridad, no una solución óptima de mochila ni de ROI bajo costos heterogéneos. Cambiar sliders
solo altera el escenario de sesión; restablecer conserva datos y caché. No cambian modelo,
supuestos financieros por defecto ni reportes históricos. SHAP queda para Hito 4.

## ADR‑011 · SHAP, sensibilidad de Gender e informe reproducible · 2026‑11‑29 · Aceptada
**Contexto.** Se requiere explicar la probabilidad usada por finanzas y cerrar el diagnóstico
y el informe, con prohibición de reentrenar o tocar modelos. El CSV carece de efectos causales
de campañas. Una ablación entrenada sin Gender sería incompatible con esa prohibición.
**Decisión.** Unificar `predecir()` y `predecir_matriz()` en la salida calibrada. SHAP usa fondo
de cien centroides `shap.kmeans` de train y PermutationExplainer con semilla de config, tres
permutaciones bidireccionales. Independent integra centroides uniformemente, sin sus pesos de
tamaño. Sumar one-hot por variable original y saldo_cero a Balance después de explicar, y
comprobar base + atribuciones contra la probabilidad calibrada. Global: muestra aleatoria de
quinientas filas de test sin consultar Exited. Persistir todas las filas test con firma de
artefactos/CSV en parquet ignorado. La app puede importar explain y cachea cascadas/explicador.
Evaluar AUC por género/país y neutralizar Gender mediante promedio de predicciones sobre sus
categorías válidas, con frecuencias de train. Etiquetarlo como sensibilidad del modelo congelado,
no como ablación reentrenada ni evidencia de equidad. Los proxies y la incertidumbre permanecen.
Verificar Balance del segmento C directamente antes de explicar el capital nulo. Generar
evidencia JSON para que el script del informe lea resultados persistidos; no codificar cifras
de rendimiento en ese script. ReportLab y renderizado página por página; máximo aproximado de
ocho páginas. Mantener los supuestos y la separación entre esperado, retrospectivo y causal.
**Consecuencias.** Aditividad observada con error máximo 5,85e-09. Top SHAP: productos, edad,
actividad; Geography cuarta. Las perturbaciones independientes pueden crear combinaciones
no observadas y sumar después no equivale a un masker agrupado; atribuciones son aproximadas,
dependen del fondo y no son causas. La sensibilidad sin Gender no sustituye una evaluación
con red reentrenada. El PDF de siete páginas expone las limitaciones y la ventaja pequeña en
ROC frente a logística; README evita enlaces a archivos excluidos. Ningún modelo se modifica.

## ADR‑012 · Predicciones trazables, incertidumbre y verificación aislada · 2026‑11‑30 · Aceptada
**Contexto.** El informe requiere IC pareados red−logística y sensibilidad financiera. El
entrenamiento original no conservó las predicciones basales. Se autoriza reconstruir solo la
logística, con preprocesador guardado y protocolo original, sin modificar los artefactos reales.
**Decisión.** Compartir `construir_logistica()` entre entrenamiento y reconstrucción. Antes de
publicar predicciones reconstruidas, exigir coincidencia de ROC-AUC, PR-AUC, Brier y ECE con
las métricas originales dentro de 1e-8. Train exporta siempre las predicciones de sus bases y
la red calibrada por CustomerId a reports/. El bootstrap reutiliza las mismas 1.000 muestras
de clientes para modelos y políticas congelados, con semilla de config; ROI es razón de sumas.
Los IC percentiles son condicionales al test y a las efectividades supuestas, no IC causales.
Cruzar efectividades 0,5/0,75/1/1,25 con costos 1/1,5 recalculando decisiones sin inferencia;
no inferir un umbral de pérdida de ventaja fuera de la rejilla. Elevar SHAP de tres a diez
permutaciones y comprobar el ranking en la misma muestra. Centralizar el formato español.
Verificar la cadena completa en copias sin artefactos y venv nuevos para Python 3.12 y 3.13;
comprobar hashes del models/ y PDF originales y probar SHAP en vivo sin parquet.
**Consecuencias.** Reconstrucción logística con diferencias exactamente cero en las cuatro
métricas. Top tres SHAP estable: productos, edad y actividad. El PDF tiene ocho páginas e
incluye IC, sensibilidad y matriz observada. Se conservan los supuestos financieros y la
referencia original. Se declara Python >=3.11,<3.14 por compatibilidad de dependencias fijadas.
La tolerancia propuesta para futuros entrenamientos no deterministas es absoluta: ROC 0,01,
PR 0,02, Brier 0,01 y ECE 0,01; requiere revisión humana si cambian las cifras del informe y no
reemplaza los criterios mínimos de calidad. Models/, PDF, figuras, JSON y predicciones se
versionan; data/processed/, entornos y temporales se regeneran y se ignoran.
