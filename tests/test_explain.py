import numpy as np
import pytest

from deep_retention import config as C
from deep_retention import explain, inference

NOMBRES = C.NUM_COLS + ["Geography_France", "Geography_Germany", "Geography_Spain",
                       "Gender_Female", "Gender_Male", "NumOfProducts_1", "NumOfProducts_2",
                       "NumOfProducts_3", "NumOfProducts_4"] + C.BIN_COLS


def test_agregar_one_hot_y_saldo_cero_sin_perder_aditividad():
    valores = np.arange(34, dtype=float).reshape(2, 17) / 100
    agregado = explain.agregar_valores(valores, NOMBRES)
    assert agregado.shape == (2, len(explain.VARIABLES))
    for variable, columnas in {
        "Balance": [3, 16], "Geography": [5, 6, 7], "Gender": [8, 9],
        "NumOfProducts": [10, 11, 12, 13],
    }.items():
        np.testing.assert_allclose(agregado[:, explain.VARIABLES.index(variable)],
                                   valores[:, columnas].sum(axis=1))
    np.testing.assert_allclose(agregado.sum(axis=1), valores.sum(axis=1))


def test_agregacion_rechaza_columnas_desconocidas_y_dimensiones():
    with pytest.raises(ValueError, match="desconocida"):
        explain.agregar_valores(np.zeros((1, 1)), ["Complain"])
    with pytest.raises(ValueError):
        explain.agregar_valores(np.zeros((2, 2)), NOMBRES)


@pytest.mark.skipif(not C.MODEL_PATH.is_file(), reason="Integración: requiere artefactos de train")
def test_shap_real_individual_suma_probabilidad_calibrada_y_no_usa_target():
    cliente = inference.cargar_clientes().iloc[[0]]
    sin_target = cliente.drop(columns=[C.TARGET, *C.LEAKAGE_COLS])
    valores = explain.explicar_cliente(sin_target)
    p = inference.predecir(cliente).iloc[0]
    assert valores["base"] + valores[explain.VARIABLES].sum() == pytest.approx(
        p, abs=C.SHAP_TOLERANCIA,
    )
    assert valores.p_fuga == pytest.approx(p, abs=C.SHAP_TOLERANCIA)


def test_explicar_cliente_exige_una_fila():
    import pandas as pd

    with pytest.raises(ValueError):
        explain.explicar_cliente(pd.DataFrame())


@pytest.mark.skipif(not C.MODEL_PATH.is_file(), reason="Integración: requiere artefactos de train")
def test_predecir_matriz_igual_a_predecir_y_valida_entradas():
    clientes = inference.cargar_clientes().head(3)
    x = inference.cargar_artefactos().preprocesador.transform(clientes[C.FEATURE_COLS])
    np.testing.assert_allclose(inference.predecir_matriz(x), inference.predecir(clientes),
                               atol=1e-7)
    assert inference.predecir_matriz(np.empty((0, C.N_ENTRADAS))).size == 0
    for invalida in (np.zeros((1, 16)), np.full((1, 17), np.nan), np.zeros(17)):
        with pytest.raises(ValueError):
            inference.predecir_matriz(invalida)
