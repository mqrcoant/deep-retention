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
streamlit run app/Inicio.py       # app: Buscador · Cartera · Simulador
```

## Estructura
| Ruta | Contenido |
|---|---|
| `src/deep_retention/` | Paquete: datos, preprocesamiento, red, entrenamiento, evaluación, SHAP, finanzas e inferencia |
| `app/` | Aplicación Streamlit (3 vistas) |
| `models/` | Modelo entrenado, preprocesador, calibrador y métricas |
| `data/raw/` | `Customer-Churn-Records.csv` (10.000 clientes) |
| `notebooks/` | Exploración de datos |
| `docs/` | Enunciado, propuesta técnica, resumen y registro de decisiones |
| `tests/` | Pruebas del motor financiero y de los datos |

## Decisiones clave
- **`Complain` se excluye**: es fuga de datos (con ella el ROC‑AUC llega a 0,999). Ver
  [`docs/decisiones.md`](docs/decisiones.md).
- Las probabilidades se **calibran** (Platt) antes de entrar en la fórmula financiera.
- Margen, costos y efectividades son **supuestos documentados** y editables en
  `src/deep_retention/config.py` y en el simulador.

## Documentación
- [Propuesta técnica v2](docs/propuesta.html) · [Resumen](docs/resumen.html) · [Enunciado](docs/enunciado.md)
- Instrucciones para agentes de IA: [`AGENTS.md`](AGENTS.md)
