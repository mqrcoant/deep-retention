"""Configuración central: rutas, semilla, columnas y supuestos financieros.

Todo número "de negocio" vive aquí. El resto del código lo importa y no
define constantes propias. Si cambias un supuesto, documenta el cambio en
CONTEXT.md y en docs/decisiones.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "Customer-Churn-Records.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PATH = MODELS_DIR / "modelo.keras"
PREPROCESSOR_PATH = MODELS_DIR / "preprocesador.joblib"
CALIBRATOR_PATH = MODELS_DIR / "calibrador.joblib"
METRICS_PATH = MODELS_DIR / "metricas.json"
POLICIES_PATH = REPORTS_DIR / "politicas_test.json"
PROFIT_CURVE_PATH = REPORTS_DIR / "curva_ganancia_test.csv"
PROFIT_FIGURE_PATH = FIGURES_DIR / "curva_ganancia_test.png"

# Solo línea base comparativa; nunca se usa para decidir la política selectiva.
UMBRAL_BASE = 0.5

# ── Reproducibilidad ─────────────────────────────────────────────────────
SEED = 42
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}  # estratificado por TARGET

# ── Columnas ─────────────────────────────────────────────────────────────
TARGET = "Exited"
ID_COL = "CustomerId"
DROP_COLS = ["RowNumber", "Surname"]
# Complain: 2.034 de 2.044 quejosos abandonan → fuga de datos (ADR-002).
LEAKAGE_COLS = ["Complain"]
# Sin señal en el EDA (tasa de fuga plana). Fuera del modelo por defecto (ADR-003).
UNUSED_COLS = ["Satisfaction Score", "Card Type", "Point Earned"]

NUM_COLS = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]
BIN_COLS = ["HasCrCard", "IsActiveMember", "saldo_cero"]  # saldo_cero se deriva
CAT_COLS = ["Geography", "Gender", "NumOfProducts"]  # NumOfProducts: efecto en U
FEATURE_COLS = NUM_COLS + BIN_COLS + CAT_COLS

# Dominio de entrada para clientes nuevos; saldo_cero siempre se deriva de Balance.
CLIENTE_CATEGORIAS = {
    "Geography": ("France", "Germany", "Spain"),
    "Gender": ("Female", "Male"),
    "NumOfProducts": (1, 2, 3, 4),
    "HasCrCard": (0, 1),
    "IsActiveMember": (0, 1),
}
CLIENTE_ENTEROS = ("CreditScore", "Age", "Tenure", "NumOfProducts")
CLIENTE_POSITIVOS = ("CreditScore", "Age")

EXPECTED_RAW_COLS = [
    "RowNumber", "CustomerId", "Surname", "CreditScore", "Geography", "Gender",
    "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember",
    "EstimatedSalary", "Exited", "Complain", "Satisfaction Score", "Card Type",
    "Point Earned",
]

# ── Red neuronal (propuesta §4) ──────────────────────────────────────────
MLP = {
    "capas": [128, 64],
    "dropout": [0.3, 0.2],
    "batch_norm_primera": True,
    "learning_rate": 1e-3,
    "batch_size": 256,
    "epochs_max": 200,
    "early_stopping_patience": 15,
    "reduce_lr_patience": 5,
    "reduce_lr_factor": 0.5,
}


# ── Supuestos financieros (propuesta §2 y §7) ────────────────────────────
@dataclass(frozen=True)
class MarginAssumptions:
    """Margen anual M = spread·saldo + fee·productos + tarjeta·tiene_tarjeta − servicio."""

    spread: float = 0.025          # 2,5 % sobre el saldo
    fee_per_product: float = 60.0  # $ por producto contratado
    card_income: float = 90.0      # $ por tener tarjeta
    service_cost: float = 120.0    # $ costo anual de atender al cliente
    horizon_years: float = 1.0


@dataclass(frozen=True)
class Incentive:
    id: str
    nombre: str
    costo: float          # c_i, $ por cliente
    efectividad: float    # e_i, prob. de evitar la fuga si se aplica
    saldo_min: float = 0.0
    saldo_max: float = math.inf   # exclusivo
    segmento: str = "B"           # "A" = retención prioritaria, "B" = automatizada

    def elegible(self, saldo: float) -> bool:
        return self.saldo_min <= saldo < self.saldo_max


CATALOG: tuple[Incentive, ...] = (
    # ≥ $150.000 ≈ percentil 90 del saldo (969 clientes). v1 usaba $100.000 = 48 % de la cartera.
    Incentive("vip", "Gestor VIP + tarifa plana", 400.0, 0.45, saldo_min=150_000, segmento="A"),
    Incentive("exo", "Exoneración de comisiones (12 meses)", 150.0, 0.28,
              saldo_min=25_000, saldo_max=150_000),
    Incentive("bon", "Bonificación transaccional", 50.0, 0.20),
)


@dataclass(frozen=True)
class DecisionRules:
    p_min: float = 0.30   # no se interviene por debajo (fila D del enunciado). 0 = fórmula pura
    p_high: float = 0.65  # banda de riesgo crítico (filas A/B/C del enunciado)
    p_low: float = 0.30   # banda "Estable" para etiquetar cuando no se interviene


@dataclass(frozen=True)
class FinanceConfig:
    margen: MarginAssumptions = field(default_factory=MarginAssumptions)
    catalogo: tuple[Incentive, ...] = CATALOG
    reglas: DecisionRules = field(default_factory=DecisionRules)


DEFAULT_FINANCE = FinanceConfig()

# Explicabilidad/evaluación e informe. No cambian los supuestos de retención.
N_ENTRADAS = 17
SHAP_FONDO = 100
SHAP_GLOBAL_CLIENTES = 500
SHAP_PERMUTACIONES = 10
SHAP_TOLERANCIA = 1e-6
SHAP_PATH = DATA_PROCESSED / "shap.parquet"
SHAP_GLOBAL_PATH = REPORTS_DIR / "shap_global.json"
SESGO_PATH = REPORTS_DIR / "sesgo.json"
EVIDENCIA_PATH = REPORTS_DIR / "evidencia_informe.json"
INFORME_PATH = REPORTS_DIR / "informe_ejecutivo.pdf"
REENTRENAMIENTO_MESES = 3
ECE_REENTRENAMIENTO = 0.05
BOOTSTRAP_REPLICAS = 1000
INTERVALO_CONFIANZA = 0.95
SENSIBILIDAD_EFECTIVIDAD = (0.5, 0.75, 1.0, 1.25)
SENSIBILIDAD_COSTO = (1.0, 1.5)
ROBUSTEZ_PATH = REPORTS_DIR / "robustez.json"
PREDICCIONES_TEST_PATH = REPORTS_DIR / "predicciones_test.parquet"
FIDELIDAD_TOLERANCIA = 1e-8

# Rangos de controles de la app; no alteran la configuración financiera por defecto.
SIMULADOR_RANGOS = {
    "costo": (0.0, 2000.0, 10.0),
    "efectividad": (0.0, 1.0, 0.01),
    # Mantener p_min ≤ p_high conserva las dos causas del segmento C.
    "p_min": (0.0, DEFAULT_FINANCE.reglas.p_high, 0.01),
    "spread": (0.0, 0.10, 0.001),
    "fee_per_product": (0.0, 500.0, 5.0),
    "card_income": (0.0, 500.0, 5.0),
    "service_cost": (0.0, 1000.0, 10.0),
}
