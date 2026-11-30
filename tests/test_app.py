from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from deep_retention import config as C
from deep_retention import inference


@pytest.fixture
def app_simulada(monkeypatch):
    monkeypatch.syspath_prepend(str(C.ROOT / "app"))
    import ui

    ui.puntuar_cartera.clear()
    ui.puntuar_cliente.clear()
    ui.cargar_modelo.clear()
    df = inference.cargar_clientes().head(24).copy()
    df["es_test"] = True
    monkeypatch.setattr(inference, "cargar_clientes", lambda: df.copy())
    monkeypatch.setattr(inference, "cargar_artefactos", Mock(return_value=object()))
    predecir = Mock(side_effect=lambda frame: pd.Series(
        np.linspace(0.1, 0.9, len(frame)), index=frame.index, name="p_fuga",
    ))
    monkeypatch.setattr(inference, "predecir", predecir)
    app = AppTest.from_file(str(C.ROOT / "app" / "Inicio.py"), default_timeout=30).run()
    assert not app.exception
    yield app, predecir
    ui.puntuar_cartera.clear()
    ui.puntuar_cliente.clear()
    ui.cargar_modelo.clear()


def test_tres_paginas_busqueda_formulario_y_presupuesto(app_simulada):
    app, predecir = app_simulada
    app.switch_page("pages/1_Buscador.py").run()
    assert not app.exception
    app.text_input[0].set_value("15634602").run()
    assert not app.exception
    assert len(app.metric) == 3
    app.text_input[0].set_value("abc").run()
    assert app.warning
    app.text_input[0].set_value("999999999").run()
    assert any("No se encontró" in info.value for info in app.info)
    app.button[0].click().run()
    assert not app.exception
    assert predecir.call_count == 2  # cartera y formulario
    app.switch_page("pages/2_Cartera.py").run()
    assert not app.exception and len(app.metric) == 6
    assert len(app.dataframe) == 5
    app.number_input[0].set_value(0.0).run()
    presupuesto = app.dataframe[-1].value
    assert (presupuesto.inversion == 0).all()
    app.radio[0].set_value("Cartera completa").run()
    app.radio[1].set_value("Retrospectivo").run()
    assert not app.exception


def test_simulador_no_vuelve_a_predecir_y_restablece(app_simulada):
    app, predecir = app_simulada
    app.switch_page("pages/3_Simulador.py").run()
    assert not app.exception
    inicial = app.metric[0].value
    assert predecir.call_count == 1
    app.slider(key="sim_efectividad_vip").set_value(0.0)
    app.slider(key="sim_efectividad_exo").set_value(0.0)
    app.slider(key="sim_efectividad_bon").set_value(0.0).run()
    assert not app.exception
    assert app.metric[0].value != inicial
    assert app.metric[1].value == "No definido"
    assert predecir.call_count == 1
    app.button[0].click().run()
    assert app.metric[0].value == inicial
    assert predecir.call_count == 1
    app.slider(key="sim_p_min").set_value(C.DEFAULT_FINANCE.reglas.p_high).run()
    assert not app.exception
    assert predecir.call_count == 1


@pytest.mark.parametrize("pagina", ["Inicio.py", "pages/1_Buscador.py", "pages/2_Cartera.py",
                                   "pages/3_Simulador.py"])
def test_aviso_modelo_ausente(pagina, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(C.ROOT / "app"))
    monkeypatch.setattr(C, "MODEL_PATH", tmp_path / "modelo_ausente.keras")
    app = AppTest.from_file(str(C.ROOT / "app" / pagina), default_timeout=30).run()
    assert not app.exception
    assert any("Faltan archivos necesarios" in w.value for w in app.warning)
