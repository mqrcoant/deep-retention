"""Explicabilidad con SHAP (propuesta §6).

TODO (Hito 4):
  - fondo = shap.kmeans(X_train, 100)
  - explainer = shap.PermutationExplainer(inference.predecir_matriz, fondo)
  - agregar columnas one-hot por variable original antes de graficar
  - global: beeswarm con ~500 clientes de test → top-3 factores para el informe
  - individual: cascada para el buscador; precalcular la cartera → data/processed/shap.parquet
"""
