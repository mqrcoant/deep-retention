import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from deep_retention import config as C
from deep_retention.evaluate import comparar_politicas, curva_ganancia
from deep_retention.finance import decidir, kpis_cartera


@pytest.fixture
def clientes():
    """Los cinco ejemplos de negocio, con salidas históricas conocidas."""
    return pd.DataFrame({
        "p_fuga": [0.72, 0.70, 0.81, 0.78, 0.12],
        "Balance": [160_000, 60_000, 0, 8_000, 150_000],
        "NumOfProducts": [2, 1, 1, 1, 3],
        "HasCrCard": [1, 1, 0, 0, 1],
        "Exited": [1, 0, 1, 1, 0],
    }, index=[9, 9, 4, 2, 7])


def test_comparacion_ejemplos_a_mano(clientes):
    original = clientes.copy(deep=True)
    tabla = comparar_politicas(clientes)
    todos, selectiva = tabla.loc["retener_todos"], tabla.loc["selectiva"]
    assert todos.clientes_intervenidos == 4
    assert todos.inversion == 650
    assert todos.beneficio_esperado == pytest.approx(987.16)
    assert todos.beneficio_retrospectivo == pytest.approx(1206.5)
    assert selectiva.clientes_intervenidos == 2
    assert selectiva.inversion == 450
    assert selectiva.beneficio_esperado == pytest.approx(1089.36)
    assert selectiva.beneficio_retrospectivo == pytest.approx(1390.5)
    assert selectiva.roi_retrospectivo == pytest.approx(1390.5 / 450)
    assert selectiva.salidas_reales_intervenidas == 1
    kpis = kpis_cartera(clientes, decidir(clientes))
    assert selectiva.retorno_esperado == pytest.approx(kpis["retorno_esperado"])
    assert selectiva.roi_esperado == pytest.approx(kpis["roi"])
    pd.testing.assert_frame_equal(clientes, original)


def test_umbrales_fronteras_y_elegibilidad():
    df = pd.DataFrame({
        "p_fuga": [0.65, 0.50, 0.30, 0.299],
        "Balance": [150_000, 25_000, 24_999, 150_000],
        "NumOfProducts": [2, 2, 4, 2], "HasCrCard": [1] * 4, "Exited": [1, 0, 1, 0],
    })
    tabla = comparar_politicas(df)
    assert tabla.loc["retener_todos", "clientes_intervenidos"] == 1
    assert tabla.loc["retener_todos", "inversion"] == 400
    assert tabla.loc["umbral_fijo", "clientes_intervenidos"] == 2
    assert tabla.loc["umbral_fijo", "inversion"] == 550
    assert tabla.loc["selectiva", "clientes_intervenidos"] == 3


def test_curva_origen_acumulados_y_mismo_total_que_comparacion(clientes):
    tabla = comparar_politicas(clientes)
    curva = curva_ganancia(clientes)
    for politica, grupo in curva.groupby("politica", sort=False):
        origen, final = grupo.iloc[0], grupo.iloc[-1]
        assert origen.clientes_intervenidos == origen.porcentaje_cartera == 0
        assert origen.inversion_acumulada == origen.beneficio_esperado_acumulado == 0
        assert final.beneficio_esperado_acumulado == pytest.approx(
            tabla.loc[politica, "beneficio_esperado"],
        )
        assert final.beneficio_retrospectivo_acumulado == pytest.approx(
            tabla.loc[politica, "beneficio_retrospectivo"],
        )
        assert final.inversion_acumulada == tabla.loc[politica, "inversion"]
        assert final.porcentaje_cartera == 100 * tabla.loc[politica, "clientes_intervenidos"] / 5
        assert grupo.iloc[1:].ganancia_optima_esperada.dropna().is_monotonic_decreasing
    selectiva = curva.loc[curva.politica == "selectiva"]
    assert selectiva.posicion.tolist() == [-1, 0, 1]
    # Índices repetidos conservados, cada paso corresponde a una fila distinta.
    assert selectiva.cliente_indice.iloc[1:].tolist() == [9, 9]
    assert selectiva.beneficio_retrospectivo_acumulado.iloc[-1] < (
        selectiva.beneficio_retrospectivo_acumulado.max()
    )  # Intervenir a quien se quedó cuesta dinero, aunque G esperado sea positivo.


def test_exited_no_se_usa_para_decidir_ni_ordenar(clientes):
    invertidos = clientes.assign(Exited=1-clientes.Exited)
    a, b = curva_ganancia(clientes), curva_ganancia(invertidos)
    columnas = [col for col in a if "retrospectiv" not in col]
    pd.testing.assert_frame_equal(a[columnas], b[columnas])
    pd.testing.assert_frame_equal(
        comparar_politicas(clientes).drop(columns=[
            "salidas_reales_intervenidas", "retorno_retrospectivo",
            "beneficio_retrospectivo", "roi_retrospectivo", "roi_marginal_retrospectivo",
        ]),
        comparar_politicas(invertidos).drop(columns=[
            "salidas_reales_intervenidas", "retorno_retrospectivo",
            "beneficio_retrospectivo", "roi_retrospectivo", "roi_marginal_retrospectivo",
        ]),
    )


def test_cfg_alternativa_g_cero_no_interviene_y_columna_personalizada():
    cfg = C.FinanceConfig(
        margen=C.MarginAssumptions(spread=0, fee_per_product=100, card_income=0, service_cost=0),
        catalogo=(C.Incentive("x", "Prueba", 10, 0.5),),
        reglas=C.DecisionRules(p_min=0),
    )
    df = pd.DataFrame({"probabilidad": [0.2, 0.4], "Balance": [0, 0],
                       "NumOfProducts": [1, 1], "HasCrCard": [0, 0], "Exited": [0, 1]})
    tabla = comparar_politicas(df, p_col="probabilidad", cfg=cfg)
    assert tabla.loc["selectiva", "clientes_intervenidos"] == 1
    assert tabla.loc["selectiva", "beneficio_esperado"] == pytest.approx(10)
    curva = curva_ganancia(df, p_col="probabilidad", cfg=cfg)
    assert curva.loc[curva.politica == "selectiva", "posicion"].tolist() == [-1, 1]


@pytest.mark.parametrize("vacio", [False, True])
def test_sin_intervenciones_y_cartera_vacia(clientes, vacio):
    df = clientes.iloc[:0] if vacio else clientes.assign(p_fuga=0)
    tabla = comparar_politicas(df)
    if not vacio:
        assert tabla.loc["indiscriminada", "clientes_intervenidos"] == len(df)
        assert tabla.loc["indiscriminada", "beneficio_esperado"] == -1050
    tabla = tabla.drop(index="indiscriminada")
    assert (tabla.clientes_intervenidos == 0).all()
    assert (tabla.inversion == 0).all()
    assert (tabla.beneficio_esperado == 0).all()
    assert tabla.roi_esperado.isna().all()
    curva = curva_ganancia(df)
    assert len(curva) == 5 + len(df)
    assert (curva.loc[curva.politica != "indiscriminada",
                      "beneficio_retrospectivo_acumulado"] == 0).all()


def test_sin_incentivo_elegible_no_paga(clientes):
    cfg = replace(C.DEFAULT_FINANCE, catalogo=(C.Incentive("x", "Fuera", 10, 0.2,
                                                            saldo_min=1_000_000),))
    assert (comparar_politicas(clientes, cfg=cfg).inversion == 0).all()


def test_empates_conservan_orden_entrada(clientes):
    df = pd.concat([clientes.iloc[[0]]] * 3, ignore_index=True)
    curva = curva_ganancia(df)
    assert curva.loc[curva.politica == "selectiva", "posicion"].tolist() == [-1, 0, 1, 2]


def test_selectiva_no_gana_por_definicion_en_toda_cartera(clientes):
    # Un crítico solvente idéntico en ambas políticas produce empate.
    tabla = comparar_politicas(clientes.iloc[[0]])
    assert tabla.loc["selectiva", "beneficio_retrospectivo"] == (
        tabla.loc["retener_todos", "beneficio_retrospectivo"]
    )


@pytest.mark.parametrize("campo,valor", [
    ("p_fuga", np.nan), ("p_fuga", 1.1), ("p_fuga", -0.1),
    ("Exited", 2), ("Balance", np.inf), ("Balance", -1),
    ("NumOfProducts", 1.5), ("HasCrCard", 2),
])
@pytest.mark.parametrize("funcion", [comparar_politicas, curva_ganancia])
def test_negocio_rechaza_entradas_invalidas(clientes, campo, valor, funcion):
    with pytest.raises(ValueError):
        funcion(clientes.assign(**{campo: valor}))


@pytest.mark.parametrize("funcion", [comparar_politicas, curva_ganancia])
def test_negocio_rechaza_columnas_faltantes(clientes, funcion):
    with pytest.raises(ValueError, match="Faltan columnas"):
        funcion(clientes.drop(columns="Exited"))


@pytest.mark.parametrize("funcion", [comparar_politicas, curva_ganancia])
def test_negocio_rechaza_catalogo_ambiguo_y_columnas_duplicadas(clientes, funcion):
    with pytest.raises(ValueError, match="catálogo"):
        funcion(clientes, cfg=replace(C.DEFAULT_FINANCE, catalogo=()))
    inc = C.DEFAULT_FINANCE.catalogo[0]
    with pytest.raises(ValueError, match="únicos"):
        funcion(clientes, cfg=replace(C.DEFAULT_FINANCE, catalogo=(inc, inc)))
    with pytest.raises(ValueError, match="duplicadas"):
        funcion(pd.concat([clientes, clientes[["Exited"]]], axis=1))


def test_main_exporta_informe_curva_y_figura_sin_entrenar(clientes, monkeypatch, tmp_path):
    from deep_retention import data, evaluate, inference

    monkeypatch.setattr(data, "cargar", lambda: clientes)
    monkeypatch.setattr(data, "particionar", lambda df: {"test": df})
    monkeypatch.setattr(inference, "predecir", lambda df: df["p_fuga"])
    monkeypatch.setattr(C, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(C, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(C, "POLICIES_PATH", tmp_path / "politicas.json")
    monkeypatch.setattr(C, "PROFIT_CURVE_PATH", tmp_path / "curva.csv")
    monkeypatch.setattr(C, "PROFIT_FIGURE_PATH", tmp_path / "figures" / "curva.png")
    evaluate.main()
    informe = json.loads(C.POLICIES_PATH.read_text(encoding="utf-8"))
    assert informe["filas_test"] == 5
    assert informe["ventaja_selectiva_vs_todos"]["retrospectiva"] == pytest.approx(184)
    assert len(informe["politicas"]) == 5
    cero = next(fila for fila in informe["politicas"] if fila["politica"] == "sin_intervencion")
    assert cero["roi_esperado"] is cero["roi_retrospectivo"] is None
    assert informe["kpis_selectiva"]["ahorro_por_no_retener"] == 50
    curva = pd.read_csv(C.PROFIT_CURVE_PATH)
    assert len(curva) == 5 + 4 + 4 + 2 + 5
    assert C.PROFIT_FIGURE_PATH.read_bytes().startswith(b"\x89PNG")


def test_indiscriminada_y_cero_verdadero(clientes):
    tabla = comparar_politicas(clientes)
    indiscriminada = tabla.loc["indiscriminada"]
    assert indiscriminada.clientes_intervenidos == 5
    assert indiscriminada.inversion == 1050
    assert indiscriminada.beneficio_esperado == pytest.approx(797.76)
    assert indiscriminada.beneficio_retrospectivo == pytest.approx(806.5)
    cero = tabla.loc["sin_intervencion"]
    for campo in ["inversion", "clientes_intervenidos", "retorno_esperado",
                  "retorno_retrospectivo", "beneficio_esperado", "beneficio_retrospectivo"]:
        assert cero[campo] == 0
    assert cero.roi_esperado is cero.roi_retrospectivo is None
    # La asignación indiscriminada es independiente de p y del abandono real.
    curva = curva_ganancia(clientes.assign(p_fuga=0))
    inc = curva.loc[curva.politica == "indiscriminada"].iloc[1:]
    assert inc.sort_values("posicion").incentivo_id.tolist() == ["vip", "exo", "bon", "bon", "vip"]


def test_roi_marginal_ordenado_por_inversion_y_calculado_a_mano(clientes):
    tabla = comparar_politicas(clientes)
    assert tabla.index.tolist() == [
        "sin_intervencion", "selectiva", "retener_todos", "umbral_fijo", "indiscriminada",
    ]
    assert tabla.loc["sin_intervencion", "roi_marginal_esperado"] is None
    assert tabla.loc["selectiva", "roi_marginal_retrospectivo"] == pytest.approx(1390.5 / 450)
    assert tabla.loc["retener_todos", "roi_marginal_esperado"] == pytest.approx(-102.2 / 200)
    assert tabla.loc["indiscriminada", "roi_marginal_retrospectivo"] == pytest.approx(-400 / 400)
    assert tabla.loc["umbral_fijo", "roi_marginal_retrospectivo"] is None  # empate de gasto
    assert tabla.loc["umbral_fijo", "politica_anterior"] == "retener_todos"


def test_roi_marginal_positivo_puede_reducir_roi_promedio(clientes):
    # Un cliente crítico de bajo margen mejora el neto y reduce el rendimiento medio.
    df = clientes.iloc[[0, 4]].copy()
    df.loc[df.index[-1], "p_fuga"] = 0.5
    df.loc[df.index[-1], "Exited"] = 1
    tabla = comparar_politicas(df)
    assert tabla.loc["umbral_fijo", "roi_retrospectivo"] < tabla.loc[
        "retener_todos", "roi_retrospectivo"
    ]
    assert tabla.loc["umbral_fijo", "roi_marginal_retrospectivo"] > 0
