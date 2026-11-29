"""Inferencia: carga artefactos de models/ y puntúa clientes. La app solo usa esto y finance.

TODO (Hito 1):
  - cargar_artefactos() con caché: modelo.keras, preprocesador.joblib, calibrador.joblib
  - predecir(df) → p_fuga calibrada (Series alineada con df.index)
  - validar_cliente(dict) → errores legibles para el formulario «Cliente nuevo»
"""
