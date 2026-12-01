"""Verificación aislada con venv nuevo y AppTest; conserva intactos los artefactos origen."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def ejecutar(version: str, continuar: Path | None = None) -> Path:
    """Copia fuentes sin artefactos y ejecuta la cadena completa para una versión Python."""
    raiz_temporal = RAIZ / "tmp"
    raiz_temporal.mkdir(exist_ok=True)
    destino = (
        continuar.resolve()
        if continuar
        else Path(tempfile.mkdtemp(prefix=f"verificacion-{version}-", dir=raiz_temporal))
    )
    if not destino.is_relative_to(raiz_temporal.resolve()) or destino == raiz_temporal.resolve():
        raise ValueError("La verificación debe residir en una copia dentro de tmp/.")
    copia = destino / "repo"

    def ignorar(directorio, nombres):
        omitir = {
            ".git",
            ".venv",
            "__pycache__",
            ".pytest_cache",
            ".ruff_cache",
            "tmp",
            ".agents",
            ".claude",
            ".codex",
            ".aws",
            ".env",
        }
        if Path(directorio) == RAIZ:
            omitir |= {"models", "reports"}
        if Path(directorio) == RAIZ / "data":
            omitir |= {"processed"}
        return set(nombres) & omitir

    if continuar is None:
        shutil.copytree(RAIZ, copia, ignore=ignorar)
        assert not (copia / "models").exists() and not (copia / "reports").exists()
    hash_origen = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (RAIZ / "models").iterdir()
        if p.is_file()
    }
    pdf_origen = hashlib.sha256(
        (RAIZ / "reports" / "informe_ejecutivo.pdf").read_bytes()
    ).hexdigest()
    anteriores = (
        json.loads((destino / "resultado.json").read_text(encoding="utf-8"))
        if (continuar and (destino / "resultado.json").is_file())
        else {}
    )
    pasos = anteriores.get("pasos", [])

    def paso(nombre, comando):
        if any(p["paso"] == nombre and p["codigo"] == 0 for p in pasos):
            print(f"{version} · {nombre}: ya verificado", flush=True)
            return
        inicio = time.monotonic()
        print(f"{version} · {nombre}", flush=True)
        log = destino / (nombre + ".log")
        with log.open("w", encoding="utf-8") as salida:
            resultado = subprocess.run(
                comando, cwd=copia, stdout=salida, stderr=subprocess.STDOUT, text=True
            )
        pasos[:] = [p for p in pasos if p["paso"] != nombre]
        pasos.append(
            {"paso": nombre, "segundos": time.monotonic() - inicio, "codigo": resultado.returncode}
        )
        if resultado.returncode:
            print(log.read_text(encoding="utf-8")[-10000:], flush=True)
            raise RuntimeError(f"Falló {nombre}; log {log}")

    try:
        paso("venv", ["py", f"-{version}", "-m", "venv", str(copia / ".venv")])
        python = str(copia / ".venv" / "Scripts" / "python.exe")
        paso(
            "requirements",
            [
                python,
                "-m",
                "pip",
                "install",
                "-r",
                "requirements.txt",
                "--disable-pip-version-check",
                "--timeout",
                "120",
                "--retries",
                "5",
            ],
        )
        paso("editable", [python, "-m", "pip", "install", "-e", "."])
        paso("pytest_inicial", [python, "-m", "pytest", "-q"])
        for modulo in ("train", "evaluate", "diagnostico", "explain", "informe"):
            paso(modulo, [python, "-m", "deep_retention." + modulo])
        paso("pytest_completo", [python, "-m", "pytest", "-q"])
        paso("ruff", [python, "-m", "ruff", "check", "src", "tests", "app"])
        app_test = """
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path.cwd() / 'app'))
from streamlit.testing.v1 import AppTest
from deep_retention import config as C
import ui
app = AppTest.from_file('app/Inicio.py', default_timeout=180).run()
assert not app.exception, app.exception
for pagina in ['pages/1_Buscador.py', 'pages/2_Cartera.py', 'pages/3_Simulador.py']:
    app.switch_page(pagina).run()
    assert not app.exception, app.exception
with patch.object(C, 'SHAP_PATH', C.DATA_PROCESSED / 'sin_precalculo.parquet'):
    app.switch_page('pages/1_Buscador.py').run()
    app.text_input[0].set_value('15634602').run()
    assert not app.exception, app.exception
    assert any('No hay explicaciones precalculadas' in x.value for x in app.info)
    app.button(key='shap_15634602').click().run()
    assert not app.exception, app.exception
print('AppTest de las tres páginas y SHAP en vivo sin parquet: OK')
"""
        paso("apptest", [python, "-c", app_test])
        original = json.loads((RAIZ / "models" / "metricas.json").read_text(encoding="utf-8"))
        limpio = json.loads((copia / "models" / "metricas.json").read_text(encoding="utf-8"))
        diferencias = {
            nombre: {m: valores[m] - original[nombre][m] for m in valores}
            for nombre, valores in limpio.items()
            if nombre != "entrenamiento"
        }
        resumen = {
            "python": version,
            "pasos": pasos,
            "metricas_limpias": limpio,
            "diferencias_vs_referencia": diferencias,
            "coincide_exactamente": all(v == 0 for d in diferencias.values() for v in d.values()),
            "tolerancia_propuesta_absoluta": {
                "roc_auc": 0.01,
                "pr_auc": 0.02,
                "brier": 0.01,
                "ece": 0.01,
            },
        }
    except Exception as exc:
        resumen = {"python": version, "pasos": pasos, "error": str(exc)}
    actuales = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (RAIZ / "models").iterdir()
        if p.is_file()
    }
    assert actuales == hash_origen, "Se modificaron artefactos del origen"
    assert hashlib.sha256(
        (RAIZ / "reports" / "informe_ejecutivo.pdf").read_bytes()
    ).hexdigest() == (pdf_origen), "Se modificó el PDF del origen"
    resumen["origen_intacto"] = True
    (destino / "resultado.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(destino / "resultado.json", flush=True)
    if "error" in resumen:
        raise RuntimeError(resumen["error"])
    return destino


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=["3.12", "3.13"])
    parser.add_argument("--reanudar", type=Path)
    args = parser.parse_args()
    ejecutar(args.version, args.reanudar)
