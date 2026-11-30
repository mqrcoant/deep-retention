# Deep Retention

Retención selectiva de clientes bancarios con redes neuronales. Una red (MLP) estima la
probabilidad de fuga de cada cliente, se calibra, y un motor financiero recomienda gastar en
retenerlo **solo si la ganancia neta esperada supera el costo del incentivo**:

```
Gᵢ = P(fuga) × efectividadᵢ × margen − costoᵢ      →  actuar si max Gᵢ > 0
```

> 🚧 En desarrollo. Estado actual en [`CONTEXT.md`](CONTEXT.md).
> 📄 Informe ejecutivo: _pendiente_ (`reports/informe_ejecutivo.pdf`)

## Ejecución desde cero
Requisitos: Python 3.10–3.13 (3.11 o 3.12 recomendado; 3.14 aún no es compatible con TensorFlow).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows · en Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

pytest                            # pruebas
python -m deep_retention.train    # entrena y guarda los artefactos en models/
python -m deep_retention.evaluate # compara políticas en test y genera JSON, CSV y curva PNG
streamlit run app/Inicio.py       # app: Buscador · Cartera · Simulador
```

La app permite consultar clientes por ID o formulario, revisar KPIs, segmentos y cinco políticas,
y comparar tres políticas bajo el mismo límite de presupuesto. El simulador cambia supuestos
del escenario reutilizando probabilidades cacheadas; incluye restablecimiento. Test es el conjunto
por defecto, con opción de explorar la cartera completa. Si faltan artefactos en `models/`,
las vistas muestran un aviso en lugar de fallar. SHAP e informe PDF siguen pendientes.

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
- Instrucciones para agentes de IA: [`AGENTS.md`](AGENTS.md)
