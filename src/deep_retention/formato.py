"""Formato numérico español compartido por informe y tablas reproducibles."""

from __future__ import annotations

import math


def formato(valor: float | None, decimales: int = 2, tipo: str = "numero") -> str:
    """Formatea números, importes o razones; signo antes de $, sin depender del locale."""
    if valor is None or not math.isfinite(float(valor)):
        return "No definido"
    if tipo not in ("numero", "dinero", "porcentaje"):
        raise ValueError("Tipo de formato desconocido.")
    numero = float(valor) * (100 if tipo == "porcentaje" else 1)
    signo = "−" if numero < 0 else ""
    texto = f"{abs(numero):,.{decimales}f}".translate(str.maketrans(",.", ".,"))
    return signo + ("$" if tipo == "dinero" else "") + texto + (
        " %" if tipo == "porcentaje" else ""
    )
