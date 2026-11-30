"""Los 5 ejemplos resueltos de la propuesta §7 (supuestos por defecto, horizonte 1 año)."""

import pandas as pd
import pytest

from deep_retention.config import DecisionRules, FinanceConfig, Incentive
from deep_retention.finance import decidir, incentivo_por_saldo, kpis_cartera, margen

EJEMPLOS = pd.DataFrame(
    {
        "p_fuga":        [0.72,    0.70,   0.81, 0.78,  0.12],
        "Balance":       [160_000, 60_000, 0,    8_000, 150_000],
        "NumOfProducts": [2,       1,      1,    1,     3],
        "HasCrCard":     [1,       1,      0,    0,     1],
    }
)
#                margen  segmento incentivo  G*
ESPERADO = [
    (4090.0, "A", "vip", 925.16),
    (1530.0, "B", "bon", 164.20),
    (-60.0,  "C", None,  None),
    (140.0,  "C", None,  -28.16),
    (3900.0, "D", None,  43.60),
]


@pytest.fixture(scope="module")
def dec():
    return decidir(EJEMPLOS)


@pytest.mark.parametrize("i", range(5))
def test_ejemplos(dec, i):
    m, seg, inc, g = ESPERADO[i]
    fila = dec.iloc[i]
    assert fila["margen"] == pytest.approx(m)
    assert fila["segmento"] == seg
    if inc is None:
        assert pd.isna(fila["incentivo_id"])
    else:
        assert fila["incentivo_id"] == inc
    if g is None:
        assert pd.isna(fila["ganancia_neta"])
    else:
        assert fila["ganancia_neta"] == pytest.approx(g, abs=0.01)


def test_deficitario_nunca_gasta(dec):
    assert (dec.loc[dec["margen"] <= 0, "costo"] == 0).all()


def test_solo_se_gasta_con_ganancia_positiva(dec):
    gasto = dec["costo"] > 0
    assert (dec.loc[gasto, "ganancia_neta"] > 0).all()


def test_p_min_cero_sigue_formula_pura():
    cfg = FinanceConfig(reglas=DecisionRules(p_min=0.0))
    d = decidir(EJEMPLOS, cfg=cfg)
    assert d.iloc[4]["segmento"] == "B"  # cliente 5: G* = +43,6 > 0


def test_margen_escalar():
    assert margen(0, 1, 0) == pytest.approx(-60.0)


def test_kpis(dec):
    k = kpis_cartera(EJEMPLOS, dec)
    assert k["clientes_intervenidos"] == 2
    assert k["inversion"] == pytest.approx(450.0)
    assert k["clientes_criticos"] == 4
    assert k["capital_riesgo_critico"] == pytest.approx(228_000)


def test_incentivo_por_saldo_respeta_prioridad_y_elegibilidad():
    assert incentivo_por_saldo([0, 24_999, 25_000, 149_999, 150_000]).tolist() == [
        "bon", "bon", "exo", "exo", "vip",
    ]
    cfg = FinanceConfig(catalogo=(Incentive("x", "Sin opción", 20, 0.2, saldo_min=100),))
    assert incentivo_por_saldo([0, 100], cfg).tolist() == [None, "x"]
    assert incentivo_por_saldo([]).size == 0


def test_ahorro_por_no_retener_no_negativo_y_diferencia_puede_ser_negativa(dec):
    k = kpis_cartera(EJEMPLOS, dec)
    assert k["ahorro_por_no_retener"] == 50
    assert k["ahorro_por_no_retener"] >= 0
    assert "ahorro_salida_permitida" not in k
    df = EJEMPLOS.assign(p_fuga=0.4)
    k = kpis_cartera(df, decidir(df))
    assert k["ahorro_por_no_retener"] == 50
    assert k["diferencia_vs_criticos"] < 0
    assert (dec.loc[dec.margen <= 0, "costo"] == 0).all()


def test_segmento_c_causas_disjuntas_incluye_margen_cero_y_bajo_riesgo():
    df = pd.DataFrame({
        "Balance": [1000, 2400, 8000, 160_000], "NumOfProducts": [1] * 4,
        "HasCrCard": [0] * 4, "p_fuga": [0.1, 0.8, 0.78, 0.72],
    }, index=[7, 7, 9, 2])
    dec = decidir(df)
    assert dec.margen.iloc[1] == 0
    k = kpis_cartera(df, dec)
    assert k["clientes_segmento_c"] == 3
    assert k["clientes_c_margen_no_positivo"] == 2
    assert k["clientes_c_sin_incentivo_rentable"] == 1
    assert k["capital_c_margen_no_positivo"] == 3400
    assert k["capital_c_sin_incentivo_rentable"] == 8000
    assert k["capital_segmento_c"] == 11400
    assert k["ahorro_por_no_retener"] == 100


def test_ahorro_sin_deficitarios_sin_elegibles_y_vacio():
    for df in [EJEMPLOS.iloc[:0], EJEMPLOS.iloc[[0, 1, 4]]]:
        k = kpis_cartera(df, decidir(df))
        assert k["ahorro_por_no_retener"] == 0
        assert k["clientes_segmento_c"] == 0
        assert k["capital_segmento_c"] == 0
    cfg = FinanceConfig(catalogo=(Incentive("x", "Fuera", 20, 0.2, saldo_min=1_000_000),))
    assert kpis_cartera(EJEMPLOS, decidir(EJEMPLOS, cfg=cfg), cfg=cfg)[
        "ahorro_por_no_retener"
    ] == 0
