"""SHAP de la probabilidad calibrada; ejecutar python -m deep_retention.explain.

Fondo shap.kmeans(train, 100), PermutationExplainer con semilla fija, agregación
one-hot y saldo_cero antes de graficar. Global: 500 filas aleatorias de test, sin
selección por Exited. Precalcula las 1500 filas de test para cascadas de la app.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from . import inference
from .data import cargar, matriz_modelo, particionar
from .formato import formato

VARIABLES = C.NUM_COLS + [c for c in C.BIN_COLS if c != "saldo_cero"] + C.CAT_COLS


def firma_modelo() -> str:
    """Identifica artefactos y CSV para no reutilizar explicaciones obsoletas."""
    h = hashlib.sha256()
    for ruta in (C.MODEL_PATH, C.PREPROCESSOR_PATH, C.CALIBRATOR_PATH, C.DATA_RAW):
        h.update(ruta.read_bytes())
    h.update(str((C.SEED, C.SHAP_FONDO, C.SHAP_PERMUTACIONES)).encode())
    return h.hexdigest()


def agregar_valores(valores: np.ndarray, nombres: list[str]) -> np.ndarray:
    """Suma one-hot por variable original y saldo_cero en Balance sin perder aditividad."""
    valores = np.asarray(valores, dtype=float)
    if valores.ndim != 2 or valores.shape[1] != len(nombres):
        raise ValueError("Los valores SHAP deben corresponder a las columnas transformadas.")
    grupos = []
    for nombre in nombres:
        original = "Balance" if nombre == "saldo_cero" else nombre
        for categoria in C.CAT_COLS:
            if nombre.startswith(categoria + "_"):
                original = categoria
        if original not in VARIABLES:
            raise ValueError(f"Columna SHAP desconocida: {nombre}")
        grupos.append(original)
    return np.column_stack([
        valores[:, np.array(grupos) == variable].sum(axis=1) for variable in VARIABLES
    ])


@lru_cache(maxsize=1)
def construir_explicador():
    """Resume solo train; el masker integra uniformemente los cien centroides."""
    import shap

    artefactos = inference.cargar_artefactos()
    train = particionar(cargar())["train"]
    x = artefactos.preprocesador.transform(matriz_modelo(train))
    # shap.kmeans usa random_state=0 internamente; no se ajusta ningún artefacto del modelo.
    fondo = shap.kmeans(x, C.SHAP_FONDO).data
    masker = shap.maskers.Independent(fondo, max_samples=C.SHAP_FONDO)
    return shap.PermutationExplainer(inference.predecir_matriz, masker, seed=C.SEED)


def explicar_clientes(df: pd.DataFrame, permutaciones: int | None = None) -> pd.DataFrame:
    """Explica clientes sin consultar Exited; retorna SHAP agregados, base y probabilidad."""
    if df.empty:
        return pd.DataFrame(columns=["base", "p_fuga", *VARIABLES], index=df.index)
    clientes = df.assign(saldo_cero=(df.Balance == 0).astype(int))
    pre = inference.cargar_artefactos().preprocesador
    x = pre.transform(matriz_modelo(clientes))
    explicacion = construir_explicador()(
        x, max_evals=(permutaciones or C.SHAP_PERMUTACIONES) * (2 * x.shape[1] + 1), silent=True,
    )
    valores = agregar_valores(explicacion.values, list(pre.get_feature_names_out()))
    p = inference.predecir_matriz(x)
    base = np.asarray(explicacion.base_values).ravel()
    np.testing.assert_allclose(base + valores.sum(axis=1), p, atol=C.SHAP_TOLERANCIA, rtol=0)
    resultado = pd.DataFrame(valores, index=df.index, columns=VARIABLES)
    resultado.insert(0, "p_fuga", p)
    resultado.insert(0, "base", base)
    return resultado


def explicar_cliente(cliente: pd.DataFrame) -> pd.Series:
    """Devuelve una explicación agregada individual, también para un cliente nuevo."""
    if len(cliente) != 1:
        raise ValueError("Se requiere exactamente un cliente.")
    return explicar_clientes(cliente).iloc[0]


def cascada(valores: pd.Series):
    """Devuelve una figura cascada de probabilidad, sin recalcular SHAP."""
    import matplotlib.pyplot as plt
    import shap

    explicacion = shap.Explanation(
        values=valores[VARIABLES].to_numpy(dtype=float), base_values=float(valores["base"]),
        feature_names=VARIABLES,
    )
    shap.plots.waterfall(explicacion, max_display=len(VARIABLES), show=False)
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def main() -> None:
    """Precalcula test y genera figuras globales y ranking de factores sin selección por y."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    from matplotlib.ticker import FuncFormatter

    test = particionar(cargar())["test"]
    firma = firma_modelo()
    todos = pd.read_parquet(C.SHAP_PATH) if C.SHAP_PATH.is_file() else pd.DataFrame()
    reutilizable = (len(todos) == len(test) and "firma" in todos
                    and (todos.firma == firma).all() and todos.index.equals(test.index))
    if not reutilizable:
        partes = []
        for inicio in range(0, len(test), C.SHAP_FONDO):
            lote = test.iloc[inicio:inicio + C.SHAP_FONDO]
            valores = explicar_clientes(lote)
            valores.insert(0, C.ID_COL, lote[C.ID_COL])
            partes.append(valores)
            print(f"SHAP: {min(inicio + len(lote), len(test))}/{len(test)}", flush=True)
        todos = pd.concat(partes)
        todos["firma"] = firma
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    todos.to_parquet(C.SHAP_PATH)
    muestra = test.sample(n=min(C.SHAP_GLOBAL_CLIENTES, len(test)), random_state=C.SEED)
    valores = todos.loc[muestra.index]
    medias = valores[VARIABLES].abs().mean().sort_values(ascending=False)
    datos = muestra[VARIABLES].copy()
    for col in ("Geography", "Gender"):
        datos[col] = pd.Categorical(datos[col], categories=C.CLIENTE_CATEGORIAS[col]).codes
    exp = shap.Explanation(values=valores[VARIABLES].to_numpy(),
                           base_values=valores.base.to_numpy(), data=datos.to_numpy(dtype=float),
                           feature_names=VARIABLES)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    shap.plots.beeswarm(exp, max_display=len(VARIABLES), show=False)
    plt.gcf().set_size_inches(9, 5)
    for texto in plt.gcf().findobj(match=matplotlib.text.Text):
        texto.set_fontsize(13)
    plt.gcf().axes[0].xaxis.set_major_formatter(FuncFormatter(lambda x, pos: formato(x, 1)))
    plt.tight_layout()
    plt.savefig(C.FIGURES_DIR / "shap_beeswarm.png", dpi=160)
    plt.close()
    fig, ax = plt.subplots(figsize=(9, 5))
    medias.sort_values().plot.barh(ax=ax, color="#2463A6")
    ax.set(xlabel="Media |SHAP| (probabilidad calibrada)", title="Importancia global agregada")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: formato(x, 2)))
    for texto in fig.findobj(match=matplotlib.text.Text):
        texto.set_fontsize(13)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "shap_importancia.png", dpi=160)
    plt.close(fig)
    resumen = {
        "clientes_test": len(test), "clientes_global": len(muestra), "fondo_train": C.SHAP_FONDO,
        "semilla": C.SEED, "permutaciones": C.SHAP_PERMUTACIONES,
        "top_3": medias.index[:3].tolist(), "importancia_media_absoluta": medias.to_dict(),
        "error_aditividad_max": float(abs(todos.base + todos[VARIABLES].sum(axis=1)
                                           - todos.p_fuga).max()),
        "nota": "Atribuciones interventionales aproximadas, no causas. One-hot y saldo_cero "
        "se agregan después de explicar; las máscaras pueden crear combinaciones no observadas. "
        "Colores categóricos: Geography France=0/Germany=1/Spain=2; Gender Female=0/Male=1.",
        "eda_contraste": {
            variable: {"posicion": int(medias.index.get_loc(variable)) + 1,
                       "media_shap_grupo": float(valores.loc[mascara, variable].mean())}
            for variable, mascara in {
                "NumOfProducts": muestra.NumOfProducts >= 3,
                "Age": muestra.Age > muestra.Age.median(),
                "Geography": muestra.Geography == "Germany",
                "IsActiveMember": muestra.IsActiveMember == 0,
            }.items()
        },
    }
    if C.SHAP_GLOBAL_PATH.is_file():
        anterior = json.loads(C.SHAP_GLOBAL_PATH.read_text(encoding="utf-8"))
        if anterior.get("permutaciones") != C.SHAP_PERMUTACIONES:
            resumen["comparacion_permutaciones"] = {
                "anteriores": anterior.get("permutaciones"), "top_3_anterior": anterior["top_3"],
                "top_3_mantenido": resumen["top_3"] == anterior["top_3"],
            }
        elif "comparacion_permutaciones" in anterior:
            resumen["comparacion_permutaciones"] = anterior["comparacion_permutaciones"]
    if "comparacion_permutaciones" not in resumen and C.SHAP_PERMUTACIONES >= 10:
        referencia = explicar_clientes(muestra, permutaciones=3)
        top = referencia[VARIABLES].abs().mean().sort_values(ascending=False).index[:3].tolist()
        resumen["comparacion_permutaciones"] = {
            "anteriores": 3, "top_3_anterior": top,
            "top_3_mantenido": top == resumen["top_3"],
            "nota": "Comparación de tres permutaciones recalculada en la misma muestra global.",
        }
    C.SHAP_GLOBAL_PATH.write_text(json.dumps(resumen, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps(resumen, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
