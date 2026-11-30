import numpy as np
import pandas as pd
import pytest

from deep_retention import evaluate, finance, inference


@pytest.fixture
def decisiones():
    return pd.DataFrame({
        "incentivo_id": ["x", "x", None, "x"],
        "costo": [100, 50, 0, 20], "ganancia_neta": [10, 20, 100, 10],
    }, index=[7, 7, 2, 1])


@pytest.mark.parametrize("presupuesto,esperado", [
    (0, [False, False, False, False]), (50, [False, True, False, False]),
    (70, [False, True, False, False]),  # no salta el costo 100 para incluir el costo 20
    (150, [True, True, False, False]), (170, [True, True, False, True]),
])
def test_recorte_prefijo_sin_saltar_clientes_y_empates_estables(decisiones, presupuesto, esperado):
    original = decisiones.copy(deep=True)
    mascara = finance.recortar_presupuesto(decisiones, presupuesto)
    assert mascara.tolist() == esperado
    assert mascara.index.equals(decisiones.index)
    assert decisiones.loc[mascara.to_numpy(), "costo"].sum() <= presupuesto
    pd.testing.assert_frame_equal(decisiones, original)


def test_recorte_vacio_e_incentivos_gratuitos(decisiones):
    assert finance.recortar_presupuesto(decisiones.iloc[:0], 0).empty
    assert finance.recortar_presupuesto(decisiones.assign(costo=0), 0).sum() == 3


@pytest.mark.parametrize("limite", [-1, np.nan, np.inf])
def test_recorte_rechaza_presupuesto_invalido(decisiones, limite):
    with pytest.raises(ValueError):
        finance.recortar_presupuesto(decisiones, limite)


def test_recorte_rechaza_costos_invalidos(decisiones):
    with pytest.raises(ValueError):
        finance.recortar_presupuesto(decisiones.assign(costo=-1), 100)


def test_comparar_presupuesto_no_usa_exited_y_respalda_cero():
    df = pd.DataFrame({"p_fuga": [0.72, 0.7, 0.8, 0.12],
                       "Balance": [160_000, 60_000, 0, 150_000],
                       "NumOfProducts": [2, 1, 1, 3], "HasCrCard": [1, 1, 0, 1],
                       "Exited": [1, 0, 1, 0]})
    cero = evaluate.comparar_presupuesto(df, 0)
    assert (cero.inversion == 0).all() and cero.roi_esperado.isna().all()
    a = evaluate.comparar_presupuesto(df, 450)
    b = evaluate.comparar_presupuesto(df.assign(Exited=1-df.Exited), 450)
    assert a.index.tolist() == ["retener_todos", "umbral_fijo", "selectiva"]
    assert (a.inversion <= 450).all()
    assert a.loc["selectiva", "inversion"] == 450
    assert a.loc["selectiva", "beneficio_esperado"] == pytest.approx(1089.36)
    columnas = [col for col in a if "retrospectivo" not in col]
    pd.testing.assert_frame_equal(a[columnas], b[columnas])


def test_cargar_clientes_marca_test_sin_modificar_csv():
    df = inference.cargar_clientes()
    assert len(df) == 10_000
    assert df.es_test.sum() == 1500
    assert df.CustomerId.is_unique
    assert df.es_test.equals(inference.cargar_clientes().es_test)
