import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from deep_retention import config as C
from deep_retention import evaluate, train


def test_logistica_compartida_conserva_configuracion_original():
    assert train.construir_logistica().get_params() == LogisticRegression(
        random_state=C.SEED
    ).get_params()


def test_fidelidad_exige_las_cuatro_metricas(monkeypatch, tmp_path):
    y, p = [0, 0, 1, 1], np.array([0.1, 0.4, 0.35, 0.8])
    ruta = tmp_path / "metricas.json"
    metricas = evaluate.metricas(y, p)
    ruta.write_text(json.dumps({"regresion_logistica": metricas}), encoding="utf-8")
    monkeypatch.setattr(C, "METRICS_PATH", ruta)
    assert all(v == 0 for v in train.validar_fidelidad(y, p).values())
    for clave in metricas:
        cambiadas = {**metricas, clave: metricas[clave] + 1e-6}
        ruta.write_text(json.dumps({"regresion_logistica": cambiadas}), encoding="utf-8")
        with pytest.raises(ValueError, match="no se guardaron"):
            train.validar_fidelidad(y, p)
