"""Audita fuentes y artefactos entregables sin volcar posibles secretos."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def main() -> None:
    """Registra ubicaciones de hallazgos, nunca el valor de una credencial."""
    rutas = subprocess.check_output(
        ["git", "ls-files", "-c", "-o", "--exclude-standard"],
        cwd=RAIZ,
        text=True,
    ).splitlines()
    secretos = re.compile(
        r"AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
        r"|sk-proj-[A-Za-z0-9_-]{20,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    )
    resultado = {
        "archivos_mayores_1mb": [],
        "rutas_locales_absolutas": [],
        "secretos_potenciales": [],
        "todos_codigo": [],
        "enlaces_readme": [],
    }
    for relativa in sorted(set(rutas)):
        ruta = RAIZ / relativa
        if not ruta.is_file():
            continue
        if ruta.stat().st_size > 1024 * 1024:
            resultado["archivos_mayores_1mb"].append(
                {"ruta": relativa, "bytes": ruta.stat().st_size}
            )
        if ruta.suffix.lower() not in (".py", ".md", ".txt", ".toml", ".json", ".html"):
            continue
        for numero, linea in enumerate(ruta.read_text(encoding="utf-8").splitlines(), 1):
            localizacion = {"ruta": relativa, "linea": numero}
            if re.search(r"[A-Za-z]:[\\/]Users[\\/]", linea):
                resultado["rutas_locales_absolutas"].append(localizacion)
            if secretos.search(linea):
                resultado["secretos_potenciales"].append(localizacion)
            if relativa.startswith(("src/", "app/")) and re.search(
                r"TODO|NotImplementedError", linea
            ):
                resultado["todos_codigo"].append(localizacion)
    for enlace in re.findall(r"\]\(([^)]+)\)", (RAIZ / "README.md").read_text(encoding="utf-8")):
        if enlace.startswith("http"):
            continue
        excluido = (
            subprocess.run(
                ["git", "check-ignore", "--", enlace], cwd=RAIZ, capture_output=True
            ).returncode
            == 0
        )
        resultado["enlaces_readme"].append(
            {"ruta": enlace, "existe": (RAIZ / enlace).is_file(), "excluido": excluido}
        )
    resultado["nota_secretos"] = (
        "Patrones estáticos; no sustituye revisión de historial ni rotación."
    )
    destino = RAIZ / "reports" / "auditoria_repo.json"
    destino.write_text(json.dumps(resultado, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resultado, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
