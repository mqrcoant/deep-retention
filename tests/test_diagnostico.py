import numpy as np
import pandas as pd
import pytest

from deep_retention import diagnostico, evaluate, inference


def test_auc_por_grupo_y_clase_unica():
    df = pd.DataFrame({"Gender": ["A", "A", "B"], "Exited": [0, 1, 1],
                       "p_fuga": [0.1, 0.9, 0.8]})
    filas = evaluate.auc_por_grupo(df, "Gender")
    assert filas[0] == {"grupo": "A", "clientes": 2, "salidas": 1, "roc_auc": 1}
    assert filas[1]["roc_auc"] is None
    with pytest.raises(ValueError):
        evaluate.auc_por_grupo(df.assign(Gender=None), "Gender")


def test_fiabilidad_usa_probabilidades_crudas_y_calibradas():
    import matplotlib.pyplot as plt

    fig = evaluate.diagrama_fiabilidad([0, 0, 1, 1], [0.4, 0.7, 0.8, 0.9], [0.1, 0.2, 0.8, 0.9])
    assert len(fig.axes[0].lines) == 3
    assert fig.axes[0].lines[1].get_label().startswith("Red cruda")
    plt.close(fig)


def test_neutralizar_genero_promedia_predicciones_con_pesos_de_train(monkeypatch):
    # La salida depende de Gender; la marginalizada no depende del Gender original.
    monkeypatch.setattr(inference, "predecir_matriz", lambda x: x[:, 0] * 0.2 + x[:, 1] * 0.8)
    train = np.array([[1., 0], [1, 0], [1, 0], [0, 1]])
    x = np.array([[1., 0], [0, 1]])
    original = x.copy()
    resultado = diagnostico.neutralizar_genero(x, train, ["Gender_Female", "Gender_Male"])
    np.testing.assert_allclose(resultado, [0.35, 0.35])
    np.testing.assert_array_equal(x, original)
    with pytest.raises(ValueError):
        diagnostico.neutralizar_genero(x, train, ["Age", "Balance"])
