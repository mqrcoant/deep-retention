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
