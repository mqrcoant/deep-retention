import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from deep_retention import config as C
from deep_retention import inference


@pytest.fixture
def cliente():
    return {
        "CreditScore": 650, "Age": 40, "Tenure": 5, "Balance": 100_000.0,
        "EstimatedSalary": 60_000.0, "HasCrCard": 1, "IsActiveMember": 0,
        "Geography": "France", "Gender": "Female", "NumOfProducts": 2,
    }


@pytest.fixture(autouse=True)
def limpiar_cache():
    inference.cargar_artefactos.cache_clear()
    yield
    inference.cargar_artefactos.cache_clear()


def test_validar_cliente_solo_exige_entradas_del_modelo(cliente):
    assert inference.validar_cliente(cliente) == []
    cliente.update(Balance=0, Tenure=0, EstimatedSalary=0, Complain=1)
    assert inference.validar_cliente(cliente) == []


def test_validar_cliente_campos_ausentes(cliente):
    del cliente["Age"]
    assert inference.validar_cliente(cliente) == ["Falta el campo Age."]


@pytest.mark.parametrize("campo,valor", [
    ("Balance", -1), ("Balance", np.nan), ("Balance", np.inf),
    ("Age", 0), ("Age", 30.5), ("CreditScore", -1), ("Tenure", -1),
    ("EstimatedSalary", "60000"), ("Age", None),
    ("NumOfProducts", 0), ("NumOfProducts", 5), ("NumOfProducts", "2"),
    ("HasCrCard", 2), ("IsActiveMember", -1),
    ("Geography", "Atlantis"), ("Gender", None),
])
def test_validar_cliente_dominio_invalido(cliente, campo, valor):
    cliente[campo] = valor
    errores = inference.validar_cliente(cliente)
    assert errores and all(campo in error for error in errores)


def test_transformar_logit_incluye_extremos_finitos():
    resultado = inference.transformar_logit([0, 0.2, 0.8, 1])
    assert resultado.shape == (4, 1)
    assert np.isfinite(resultado).all()
    assert resultado[1:3, 0] == pytest.approx([np.log(0.25), np.log(4)])
    assert resultado[0, 0] < resultado[1, 0] < resultado[2, 0] < resultado[3, 0]


def test_predecir_calibra_sin_fit_y_conserva_indice(cliente, monkeypatch):
    df = pd.DataFrame([cliente, dict(cliente, Balance=0)], index=pd.Index([7, 7], name="id"))
    df["Complain"] = [0, 1]
    df["Exited"] = [1, 0]
    df["saldo_cero"] = [1, 0]  # Debe recalcularse, no confiar en el valor proporcionado.
    original = df.copy(deep=True)
    preprocesador = Mock()
    preprocesador.transform.return_value = np.ones((2, 17))
    red = Mock(return_value=np.array([[0.2], [0.8]]))
    calibrador = Mock()
    calibrador.predict_proba.return_value = np.array([[0.9, 0.1], [0.4, 0.6]])
    artefactos = inference.Artefactos(red, preprocesador, calibrador)
    monkeypatch.setattr(inference, "cargar_artefactos", lambda: artefactos)

    resultado = inference.predecir(df)

    pd.testing.assert_series_equal(resultado, pd.Series([0.1, 0.6], index=df.index, name="p_fuga"))
    pd.testing.assert_frame_equal(df, original)
    entrada = preprocesador.transform.call_args.args[0]
    assert list(entrada.columns) == C.FEATURE_COLS
    assert entrada["saldo_cero"].tolist() == [0, 1]
    assert not set(C.LEAKAGE_COLS + [C.TARGET]) & set(entrada.columns)
    np.testing.assert_allclose(
        calibrador.predict_proba.call_args.args[0], [[np.log(0.25)], [np.log(4)]]
    )
    assert red.call_args.kwargs == {"training": False}
    preprocesador.fit.assert_not_called()
    red.fit.assert_not_called()
    calibrador.fit.assert_not_called()


def test_predecir_vacio_no_carga_artefactos(cliente, monkeypatch):
    cargar = Mock(side_effect=AssertionError("No debe cargar artefactos"))
    monkeypatch.setattr(inference, "cargar_artefactos", cargar)
    df = pd.DataFrame([cliente]).iloc[:0]
    esperado = pd.Series(index=df.index, dtype=float, name="p_fuga")
    pd.testing.assert_series_equal(inference.predecir(df), esperado)


def test_predecir_rechaza_datos_invalidos_antes_de_cargar(cliente, monkeypatch):
    monkeypatch.setattr(inference, "cargar_artefactos", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="Falta el campo Age"):
        inference.predecir(pd.DataFrame([cliente]).drop(columns="Age"))
    with pytest.raises(ValueError, match="Balance"):
        inference.predecir(pd.DataFrame([dict(cliente, Balance=-1)]))
    with pytest.raises(ValueError, match="duplicadas"):
        inference.predecir(pd.DataFrame([[1, 2]], columns=["Age", "Age"]))


@pytest.mark.parametrize("faltante", ["MODEL_PATH", "PREPROCESSOR_PATH", "CALIBRATOR_PATH"])
def test_cargar_artefactos_ausentes_da_instruccion(tmp_path, monkeypatch, faltante):
    for nombre in ("MODEL_PATH", "PREPROCESSOR_PATH", "CALIBRATOR_PATH"):
        ruta = tmp_path / nombre
        monkeypatch.setattr(C, nombre, ruta)
        if nombre != faltante:
            ruta.touch()
    with pytest.raises(FileNotFoundError, match="python -m deep_retention.train"):
        inference.cargar_artefactos()


def test_cargar_artefactos_usa_cache_y_permite_recarga(tmp_path, monkeypatch):
    for nombre in ("MODEL_PATH", "PREPROCESSOR_PATH", "CALIBRATOR_PATH"):
        ruta = tmp_path / nombre
        ruta.touch()
        monkeypatch.setattr(C, nombre, ruta)
    cargar_modelo = Mock(return_value=object())
    cargar_joblib = Mock(side_effect=[object(), object(), object(), object()])
    monkeypatch.setitem(sys.modules, "keras", SimpleNamespace(
        models=SimpleNamespace(load_model=cargar_modelo),
    ))
    monkeypatch.setattr(inference.joblib, "load", cargar_joblib)

    primero = inference.cargar_artefactos()
    assert inference.cargar_artefactos() is primero
    cargar_modelo.assert_called_once_with(C.MODEL_PATH, compile=False)
    assert [llamada.args[0] for llamada in cargar_joblib.call_args_list] == [
        C.PREPROCESSOR_PATH, C.CALIBRATOR_PATH,
    ]
    inference.cargar_artefactos.cache_clear()
    assert inference.cargar_artefactos() is not primero
    assert cargar_modelo.call_count == 2
    assert cargar_joblib.call_count == 4


def test_importar_inference_no_carga_tensorflow_ni_train():
    codigo = (
        "import sys; import deep_retention.inference; "
        "assert 'tensorflow' not in sys.modules; "
        "assert 'keras' not in sys.modules; "
        "assert 'deep_retention.train' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-c", codigo], check=True, cwd=C.ROOT,
        env={**os.environ, "PYTHONPATH": str(C.ROOT / "src")},
    )
