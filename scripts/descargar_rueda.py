"""Recupera una rueda oficial ante timeouts, comprobando SHA256 publicado por PyPI."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def main(paquete: str, version: str, nombre: str) -> None:
    """Descarga a tmp/wheelhouse con reanudación y verificación de integridad oficial."""
    if Path(nombre).name != nombre or not nombre.endswith(".whl"):
        raise ValueError("Se requiere un nombre de rueda sin directorios.")
    with urllib.request.urlopen(
        f"https://pypi.org/pypi/{paquete}/{version}/json", timeout=30
    ) as respuesta:
        datos = json.load(respuesta)
    archivo = next(f for f in datos["urls"] if f["filename"] == nombre)
    carpeta = RAIZ / "tmp" / "wheelhouse"
    carpeta.mkdir(parents=True, exist_ok=True)
    parcial = carpeta / (nombre + ".part")
    for intento in range(max(64, archivo["size"] // 262144)):
        inicio = parcial.stat().st_size if parcial.exists() else 0
        if inicio == archivo["size"]:
            break
        request = urllib.request.Request(
            archivo["url"] + f"?verificacion={int(time.time())}",
            headers={
                "Range": f"bytes={inicio}-{min(inicio + 524287, archivo['size'] - 1)}",
                "User-Agent": "deep-retention-verification",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as respuesta:
                modo = "ab" if respuesta.status == 206 else "wb"
                comienzo = time.monotonic()
                with parcial.open(modo) as salida:
                    while bloque := respuesta.read1(8192):
                        salida.write(bloque)
                        salida.flush()
                        if time.monotonic() - comienzo > 20:
                            break
            print(f"Descarga: {parcial.stat().st_size}/{archivo['size']} bytes", flush=True)
        except OSError as exc:
            print(
                f"Reintento {intento + 1}: {type(exc).__name__}, bytes conservados "
                f"{parcial.stat().st_size if parcial.exists() else 0}",
                flush=True,
            )
    if (
        not parcial.exists()
        or hashlib.sha256(parcial.read_bytes()).hexdigest() != (archivo["digests"]["sha256"])
    ):
        raise RuntimeError("No se obtuvo una rueda completa con el SHA256 oficial; no se instala.")
    parcial.replace(carpeta / nombre)
    print("Rueda oficial completa y SHA256 verificado.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paquete")
    parser.add_argument("version")
    parser.add_argument("nombre")
    args = parser.parse_args()
    main(args.paquete, args.version, args.nombre)
