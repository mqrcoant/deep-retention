import json

import numpy as np
import pytest

from deep_retention.evaluate import ece, metricas


def test_metricas_con_resultados_calculados_a_mano():
    # Ranking: negativo, positivo, negativo, positivo.
    resultado = metricas([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert resultado == pytest.approx({
        "roc_auc": 0.75,
        "pr_auc": (1 + 2 / 3) / 2,
        "brier": (0.1**2 + 0.4**2 + 0.65**2 + 0.2**2) / 4,
        "ece": (0.1 + 0.4 + 0.65 + 0.2) / 4,
    })
    assert all(type(valor) is float for valor in resultado.values())
    assert json.loads(json.dumps(resultado, allow_nan=False)) == resultado


def test_metricas_prediccion_perfecta_y_extremos():
    assert metricas([0, 1, 0, 1], [0, 1, 0, 1]) == {
        "roc_auc": 1.0, "pr_auc": 1.0, "brier": 0.0, "ece": 0.0,
    }


def test_metricas_probabilidad_constante_calibrada():
    assert metricas([0, 0, 0, 1], [0.25] * 4) == pytest.approx({
        "roc_auc": 0.5, "pr_auc": 0.25, "brier": 0.1875, "ece": 0.0,
    })


def test_ece_pondera_bins_por_numero_de_clientes():
    assert ece([0, 0, 1, 1], [0.1, 0.2, 0.2, 0.9], n_bins=2) == pytest.approx(0.15)


def test_ece_fronteras_y_bins_vacios():
    assert ece([0, 1], [0, 1]) == 0
    assert ece([0, 0, 1, 1], [0, 0.5, 0.5, 1]) == 0
    assert ece([0], [0]) == 0


@pytest.mark.parametrize("y,p", [
    ([], []),
    ([0, 1], [0.2]),
    ([[0, 1]], [[0.2, 0.8]]),
    ([0, 2], [0.2, 0.8]),
    ([0, np.nan], [0.2, 0.8]),
    ([0, 1], [np.nan, 0.8]),
    ([0, 1], [0.2, np.inf]),
    ([0, 1], [-0.1, 0.8]),
    ([0, 1], [0.2, 1.1]),
])
@pytest.mark.parametrize("funcion", [metricas, ece])
def test_rechaza_vectores_invalidos(funcion, y, p):
    with pytest.raises(ValueError):
        funcion(y, p)


@pytest.mark.parametrize("y", [[0, 0], [1, 1]])
def test_metricas_exige_ambas_clases(y):
    with pytest.raises(ValueError, match="ambas clases"):
        metricas(y, [0.2, 0.8])


@pytest.mark.parametrize("n_bins", [0, -1, 1.5, True])
def test_ece_rechaza_numero_de_bins_invalido(n_bins):
    with pytest.raises(ValueError, match="entero positivo"):
        ece([0, 1], [0.2, 0.8], n_bins=n_bins)
