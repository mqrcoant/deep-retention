"""Entrenamiento: ÚNICO módulo que entrena. Ejecutar con `python -m deep_retention.train`.

Pasos (propuesta §3–§5). Cada uno escribe en models/ y nada más:
  1. data.cargar() → data.particionar()                       (70/15/15 estratificado)
  2. preprocessing.construir_preprocesador().fit(train)       → preprocesador.joblib
  3. model.construir_mlp(17) + class_weight + EarlyStopping(val_loss, 15,
     restore_best_weights) + ReduceLROnPlateau                → modelo.keras
  4. Platt: LogisticRegression sobre logit(p_val)             → calibrador.joblib
  5. Líneas base (regresión logística, HistGradientBoosting) con el mismo preprocesador
  6. evaluate.metricas(test) para red, red calibrada y bases  → metricas.json
"""

from __future__ import annotations

import keras  # noqa: F401  (falla pronto si TensorFlow no está instalado)

from . import config as C


def fijar_semillas(seed: int = C.SEED) -> None:
    keras.utils.set_random_seed(seed)  # fija random, numpy y tensorflow


def main() -> None:
    fijar_semillas()
    raise NotImplementedError("TODO (Hito 1): implementar los pasos 1–6 del docstring")


if __name__ == "__main__":
    main()
