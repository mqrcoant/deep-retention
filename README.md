# Deep Retention

Retención selectiva de clientes bancarios con redes neuronales. Una red (MLP) estima la
probabilidad de fuga de cada cliente, se calibra, y un motor financiero recomienda gastar en
retenerlo **solo si la ganancia neta esperada, tras descontar el costo, es positiva**:

```
Gᵢ = P(fuga) × efectividadᵢ × margen − costoᵢ      →  actuar si max Gᵢ > 0
```

> 📄 [Informe ejecutivo](reports/informe_ejecutivo.pdf): resultados, cinco políticas,
> explicabilidad, supuestos y protocolo de sucursales.

## Ejecución desde cero
Requisitos: Python 3.11–3.13 (NumPy 2.3 requiere 3.11 o superior;
3.14 aún no es compatible con TensorFlow 2.21).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows · en Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

pytest                            # unitarias; integraciones se omiten si faltan artefactos
python -m deep_retention.train    # entrena y guarda los artefactos en models/
python -m deep_retention.evaluate # compara políticas en test y genera JSON, CSV y curva PNG
python -m deep_retention.diagnostico # fiabilidad, grupos, sensibilidad Gender y evidencias
python -m deep_retention.explain  # SHAP global y precálculo de test (puede tardar)
python -m deep_retention.informe  # PDF desde resultados JSON y figuras, sin entrenar
pytest                            # ahora también todas las integraciones
ruff check src tests app
streamlit run app/Inicio.py       # app: Buscador · Cartera · Simulador
```

La app permite consultar clientes por ID o formulario, revisar KPIs, segmentos y cinco políticas,
y comparar tres políticas bajo el mismo límite de presupuesto. El simulador cambia supuestos
del escenario reutilizando probabilidades cacheadas; incluye restablecimiento. Test es el conjunto
por defecto, con opción de explorar la cartera completa. Si faltan artefactos en `models/`,
las vistas muestran un aviso en lugar de fallar. El Buscador incluye cascadas SHAP de la
probabilidad calibrada: usa explicaciones de test precalculadas o las calcula bajo demanda
para clientes nuevos. Si falta el precálculo, se puede regenerar con el comando explain.

## Resultados sobre test

| Modelo | ROC-AUC | PR-AUC (AP) | Brier | ECE |
|---|---:|---:|---:|---:|
| Red cruda | 0,862 | 0,700 | 0,146 | 0,169 |
| Red calibrada | 0,862 | 0,700 | 0,103 | 0,023 |
| Regresión logística | 0,846 | 0,628 | 0,114 | 0,013 |
| HistGradientBoosting | 0,862 | 0,693 | 0,105 | 0,028 |

| Política | Inversión | Neto retrospectivo | ROI medio | ROI marginal |
|---|---:|---:|---:|---:|
| Sin intervención | $0,00 | $0,00 | No definido | No definido |
| Todos los críticos | $16.950,00 | $49.824,86 | 293,95 % | 293,95 % |
| Umbral fijo | $30.050,00 | $72.480,06 | 241,20 % | 172,94 % |
| Selectiva | $40.450,00 | $101.211,36 | 250,21 % | 276,26 % |
| Indiscriminada | $207.350,00 | $21.132,45 | 10,19 % | −47,98 % |

La ventaja en ROC frente a logística es pequeña; la mejora relativa en PR-AUC es 11,4 %.
SHAP sitúa NumOfProducts, Age e IsActiveMember entre los tres factores principales.
El beneficio retrospectivo usa efectividades supuestas y no demuestra impacto causal.
Fuentes: [métricas](models/metricas.json), [políticas](reports/politicas_test.json),
[SHAP global](reports/shap_global.json) y [sensibilidad/grupos](reports/sesgo.json).
La comparación sin Gender marginaliza esa entrada en el modelo congelado; no equivale
a entrenar otro modelo sin Gender ni demuestra equidad.

## Estructura
| Ruta | Contenido |
|---|---|
| `src/deep_retention/` | Paquete: datos, preprocesamiento, red, entrenamiento, evaluación, SHAP, finanzas e inferencia |
| `app/` | Aplicación Streamlit (3 vistas) |
| `models/` | Modelo entrenado, preprocesador, calibrador y métricas |
| `data/raw/` | `Customer-Churn-Records.csv` (10.000 clientes) |
| `notebooks/` | Exploración de datos |
| `docs/` | Enunciado, propuesta técnica, resumen y registro de decisiones |
| `tests/` | Pruebas de datos, métricas, inferencia, motor financiero y políticas |

La evaluación de negocio escribe `reports/politicas_test.json`, `reports/curva_ganancia_test.csv`
y `reports/figures/curva_ganancia_test.png`. Compara retener a todos los críticos (p ≥ 0,65),
el umbral fijo 0,5 como referencia, la política selectiva, la indiscriminada a toda la
cartera y el cero sin intervención. Reporta beneficio esperado y
una estimación retrospectiva con `Exited`; esta última mantiene las efectividades supuestas
y no mide el impacto causal de una campaña. Los clientes se ordenan por G* esperado, sin
usar el resultado real para decidir. Las políticas pueden invertir montos distintos.
La tabla se ordena por inversión creciente e incluye ROI marginal esperado y retrospectivo;
ROI sin inversión o marginal sin incremento de gasto se expresa como null. El JSON también
incluye ahorro por no retener clientes con margen no positivo y las dos causas del segmento C.

## Decisiones clave
- **`Complain` se excluye**: es fuga de datos (con ella el ROC‑AUC llega a 0,999). Ver
  [`docs/decisiones.md`](docs/decisiones.md).
- Las probabilidades se **calibran** (Platt) antes de entrar en la fórmula financiera.
- Margen, costos y efectividades son **supuestos documentados** y editables en
  `src/deep_retention/config.py` y en el simulador.

## Documentación
- [Propuesta técnica v2](docs/propuesta.html) · [Resumen](docs/resumen.html) · [Enunciado](docs/enunciado.md)

## Trazabilidad, incertidumbre y versionado

El entrenamiento escribe predicciones de logística, HistGradientBoosting y red calibrada,
alineadas por CustomerId, en `reports/predicciones_test.parquet`. Diagnóstico las usa para
un bootstrap pareado de 1.000 remuestreos, sin reajustar modelos. El informe incluye IC 95 %
y sensibilidad de costos/efectividades; el ranking SHAP se comprobó con diez permutaciones.

Para el modelo de referencia que inicialmente no guardó predicciones basales se ejecutó,
con autorización, `python -m deep_retention.train --solo-logistica`: reconstruye solo la base,
exige fidelidad de las cuatro métricas dentro de 1e-8 y guarda en reports/. No se usa para
la cadena limpia: un nuevo train ya exporta las bases. Nunca reemplaza la red ni el calibrador.

Los IC 95 % de la diferencia red−logística son [0,000299; 0,030430] para ROC-AUC y
[0,040608; 0,102992] para PR-AUC: ambos excluyen cero, el primero por poco. Son intervalos
condicionales al test, sin incorporar variación de entrenamiento ni incertidumbre causal.
En la rejilla de sensibilidad evaluada la selectiva mantiene mayor beneficio retrospectivo
que la indiscriminada; no se extrapola un factor de cruce fuera de esa rejilla.

Tiempos orientativos medidos en este equipo con Python 3.13: crear el entorno unos 10 s,
instalar dependencias unos 4–5 min con descargas cacheadas, train 18 s, evaluate 8 s,
diagnostico 14 s, explain 2 min 17 s, informe menos de 1 s, pytest unos 35 s y AppTest 21 s.
Las descargas sin caché pueden dominar el tiempo total; no son una medida del entrenamiento.

Para repetir la verificación aislada en Windows, sin sobrescribir modelos ni el PDF actuales:

```bash
python scripts/verificar_desde_cero.py 3.13
python scripts/verificar_desde_cero.py 3.12
python scripts/auditar_repo.py
```

Las copias y logs quedan en tmp/, con un venv independiente; se omiten los artefactos
generados al copiar. AppTest comprueba las tres páginas y una explicación en vivo con
el parquet SHAP ausente. El script comprueba que los hashes de models/ y del PDF origen
no hayan cambiado. La auditoría estática revisa rutas locales, TODOs, archivos grandes,
patrones de secretos y enlaces de este README.

Verificación completada con Python 3.12.9 y 3.13.3: 148 tests y Ruff en verde, AppTest
correcto incluso sin el parquet SHAP. Las 16 métricas de los cuatro modelos tienen diferencia
exactamente cero frente a la referencia, y el texto completo del PDF, las políticas y los IC
también coinciden. Evidencias: [Python 3.12](reports/verificacion_3_12.json),
[Python 3.13](reports/verificacion_3_13.json) y [auditoría](reports/auditoria_repo.json).
Para futuros entrenamientos no deterministas se propone revisar diferencias absolutas mayores
que 0,01 en ROC/Brier/ECE o 0,02 en PR-AUC; no sustituye los mínimos de calidad ni autoriza
reemplazar automáticamente las cifras del informe. La fidelidad de logística exige 1e-8.

Se versionan los pesos y el resto de models/, el PDF, las figuras utilizadas y sus JSON
de evidencia, políticas, sensibilidad y métricas. Las predicciones de test se conservan para
reproducir los IC. Se excluyen data/processed/ (SHAP se regenera), .venv/, cachés, secretos
locales y tmp/ (copias de verificación, logs y renderizados). No se propone ignorar todos
los PNG/JSON de reports/: dejaría el PDF sin sus fuentes reproducibles.

## Plan de commits propuesto (sin ejecutar)

1. `feat: completa las políticas y los KPIs financieros` — Hitos 2 y 2.1.
2. `feat: incorpora las tres vistas de Streamlit` — Hito 3, cachés y presupuesto.
3. `feat: explica la probabilidad calibrada y evalúa grupos` — Hito 4, SHAP y diagnóstico.
4. `feat: añade incertidumbre y sensibilidad financiera` — bootstrap, predicciones basales y fidelidad.
5. `docs: publica el informe ejecutivo y sus evidencias` — PDF, figuras, JSON y README.
6. `test: verifica el flujo desde entornos limpios` — Hito 5, scripts y correcciones de integración.

Los cambios de archivos compartidos deben separarse por bloques al preparar esos commits.
