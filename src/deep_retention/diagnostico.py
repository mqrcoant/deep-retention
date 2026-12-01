"""Evidencias complementarias del informe, sin entrenar. Ejecutar como módulo."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from . import evaluate, finance, inference
from .data import cargar, matriz_modelo, particionar
from .formato import formato


def neutralizar_genero(x: np.ndarray, x_train: np.ndarray, nombres: list[str]) -> np.ndarray:
    """Marginaliza Gender en el modelo congelado con frecuencias exclusivas de train.

    Evalúa cada categoría one-hot válida y promedia sus probabilidades calibradas.
    No es una ablación de un modelo reentrenado; otras variables pueden ser proxies.
    """
    indices = [i for i, nombre in enumerate(nombres) if nombre.startswith("Gender_")]
    if not indices:
        raise ValueError("La matriz debe contener las columnas Gender one-hot.")
    pesos = x_train[:, indices].mean(axis=0)
    resultado = np.zeros(len(x))
    for indice, peso in zip(indices, pesos, strict=True):
        modificada = x.copy()
        modificada[:, indices] = 0
        modificada[:, indice] = 1
        resultado += peso * inference.predecir_matriz(modificada)
    return resultado


def main() -> None:
    """Genera sesgo.json, fiabilidad.png y evidencias verificadas del dataset/test."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    df = cargar()
    conjuntos = particionar(df)
    train, test = conjuntos["train"], conjuntos["test"].copy()
    artefactos = inference.cargar_artefactos()
    pre = artefactos.preprocesador
    x_train = pre.transform(matriz_modelo(train))
    x_test = pre.transform(matriz_modelo(test))
    cruda = np.asarray(artefactos.modelo(x_test.astype(np.float32), training=False)).ravel()
    test["p_fuga"] = inference.predecir_matriz(x_test)
    test["p_sin_gender"] = neutralizar_genero(x_test, x_train, list(pre.get_feature_names_out()))
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig = evaluate.diagrama_fiabilidad(test[C.TARGET], cruda, test.p_fuga)
    fig.savefig(C.FIGURES_DIR / "fiabilidad.png", dpi=160)
    plt.close(fig)
    sesgo = {
        "metodo_sin_gender": "Marginalización del modelo congelado con frecuencias de train; "
        "no es una ablación reentrenada ni demuestra equidad. Los proxies permanecen.",
        "con_gender": evaluate.metricas(test[C.TARGET], test.p_fuga),
        "sin_gender": evaluate.metricas(test[C.TARGET], test.p_sin_gender),
        "grupos": {
            columna: {"con_gender": evaluate.auc_por_grupo(test, columna),
                      "sin_gender": evaluate.auc_por_grupo(test, columna, "p_sin_gender")}
            for columna in ("Gender", "Geography")
        },
    }
    C.SESGO_PATH.write_text(json.dumps(sesgo, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    dec = finance.decidir(test)
    segmento_c = test.loc[dec.segmento == "C"]
    politicas = json.loads(C.POLICIES_PATH.read_text(encoding="utf-8"))
    presupuesto = politicas["kpis_selectiva"]["inversion"]
    evidencia = {
        "clientes_dataset": len(df), "columnas_dataset": len(C.EXPECTED_RAW_COLS),
        "tasa_fuga": float(df[C.TARGET].mean()),
        "quejosos": int((df.Complain == 1).sum()),
        "quejosos_salidos": int(((df.Complain == 1) & (df[C.TARGET] == 1)).sum()),
        "split": {k: len(v) for k, v in conjuntos.items()},
        "segmento_c_verificado": {
            "clientes": len(segmento_c), "saldo_total": float(segmento_c.Balance.sum()),
            "saldo_min": float(segmento_c.Balance.min()),
            "saldo_max": float(segmento_c.Balance.max()),
            "clientes_saldo_cero": int((segmento_c.Balance == 0).sum()),
            "clientes_margen_no_positivo": int((dec.loc[segmento_c.index, "margen"] <= 0).sum()),
        },
        "presupuesto_comun": presupuesto,
        "igual_presupuesto": json.loads(evaluate.comparar_presupuesto(test, presupuesto)
                                        .reset_index().to_json(orient="records")),
        "productos_eda": df.groupby("NumOfProducts")[C.TARGET].mean().to_dict(),
        "politicas_reproducidas": json.loads(evaluate.comparar_politicas(test)
                                            .reset_index().to_json(orient="records")),
    }
    matriz = []
    for segmento in ("A", "B", "C", "V", "D"):
        mascara = dec.segmento == segmento
        datos, decisiones = test.loc[mascara], dec.loc[mascara]
        efect = decisiones.incentivo_id.map({i.id: i.efectividad for i in C.CATALOG}).fillna(0)
        retorno_neto = datos.p_fuga * efect * decisiones.margen - decisiones.costo
        matriz.append({"segmento": segmento, "clientes": len(datos),
                       "prob_min": float(datos.p_fuga.min()) if len(datos) else None,
                       "prob_max": float(datos.p_fuga.max()) if len(datos) else None,
                       "saldo_min": float(datos.Balance.min()) if len(datos) else None,
                       "saldo_max": float(datos.Balance.max()) if len(datos) else None,
                       "decision": finance.SEGMENTOS[segmento],
                       "incentivo": ", ".join(decisiones.incentivo.unique()),
                       "costo": float(decisiones.costo.sum()),
                       "retorno_neto": float(retorno_neto.sum())})
    evidencia["matriz_segmentos"] = matriz
    C.EVIDENCIA_PATH.write_text(json.dumps(evidencia, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")
    curva = pd.read_csv(C.PROFIT_CURVE_PATH)
    with plt.rc_context({"font.size": 12}):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for politica, grupo in curva.groupby("politica", sort=False):
            if politica == "sin_intervencion":
                ax.axhline(0, color="gray", linestyle="--", label="Sin intervención")
            else:
                ax.plot(grupo.porcentaje_cartera, grupo.beneficio_retrospectivo_acumulado,
                        label=politica.replace("_", " "))
        ax.set(xlabel="Cartera intervenida (%)", ylabel="Beneficio neto estimado ($)", xlim=(0, 40),
               title="Test: beneficio retrospectivo con efectividades supuestas")
        ax.legend(fontsize=10)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: formato(x, 0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: formato(x, 0)))
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(C.FIGURES_DIR / "curva_ganancia_informe.png", dpi=160)
        plt.close(fig)
    print(json.dumps({"sesgo": sesgo, "verificacion_c": evidencia["segmento_c_verificado"]},
                     indent=2, ensure_ascii=False))
    if C.PREDICCIONES_TEST_PATH.is_file():
        from . import robustez

        robustez.main()


if __name__ == "__main__":
    main()
