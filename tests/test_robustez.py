import numpy as np
import pandas as pd
import pytest

from deep_retention import robustez
from deep_retention.formato import formato


@pytest.mark.parametrize("valor,decimales,tipo,esperado", [
    (101211.36, 2, "dinero", "$101.211,36"),
    (-23500, 2, "dinero", "−$23.500,00"), (0.862, 3, "numero", "0,862"),
    (1500, 0, "numero", "1.500"), (None, 2, "porcentaje", "No definido"),
    (2.5021, 2, "porcentaje", "250,21 %"), (1, 0, "numero", "1"),
])
def test_formato_espanol(valor, decimales, tipo, esperado):
    assert formato(valor, decimales, tipo) == esperado


def cartera():
    return pd.DataFrame({"p_fuga": [0.72, 0.70, 0.8, 0.1],
                         "Balance": [160000, 60000, 0, 0], "NumOfProducts": [2, 1, 1, 2],
                         "HasCrCard": [1, 1, 0, 1], "Exited": [1, 0, 1, 0]})


def test_bootstrap_pareado_reproducible_y_roi_cero_indefinido():
    df = cartera()
    a = robustez.bootstrap(df, df.p_fuga.to_numpy(), replicas=50)
    assert a == robustez.bootstrap(df, df.p_fuga.to_numpy(), replicas=50)
    for nombre in ("diferencia_roc_auc", "diferencia_pr_auc"):
        assert a["intervalos"][nombre]["inferior"] == 0
        assert a["intervalos"][nombre]["superior"] == 0
        assert a["intervalos"][nombre]["incluye_cero"] is True
    assert a["intervalos"]["sin_intervencion_roi"]["inferior"] is None
    with pytest.raises(ValueError):
        robustez.bootstrap(df, np.array([]))


def test_sensibilidad_recalcula_decisiones_sin_cambiar_base():
    df = cartera()
    original = df.copy(deep=True)
    resultado = robustez.sensibilidad(df)
    assert len(resultado["escenarios"]) == 24
    assert {fila["factor_costo"] for fila in resultado["escenarios"]} == {1, 1.5}
    pd.testing.assert_frame_equal(df, original)
