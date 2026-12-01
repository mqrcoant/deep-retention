import copy

import fitz
import pytest

from deep_retention import config as C
from deep_retention import informe


@pytest.mark.skipif(
    not C.ROBUSTEZ_PATH.is_file(), reason="Integración: requiere informes generados"
)
def test_informe_reproducible_lee_cifras_y_cinco_secciones(tmp_path):
    fuentes = copy.deepcopy(informe.cargar_fuentes())
    selectiva = next(f for f in fuentes["politicas"]["politicas"] if f["politica"] == "selectiva")
    selectiva["beneficio_retrospectivo"] = 123456.78
    salida = tmp_path / "informe.pdf"
    informe.generar_informe(fuentes, salida)
    with fitz.open(salida) as pdf:
        assert len(pdf) <= 8
        texto = "\n".join(pagina.get_text() for pagina in pdf)
        assert "$123.456,78" in texto  # la cifra viene del JSON, no de una constante
        for seccion in (
            "1. Resumen",
            "2. Arquitectura",
            "3. Matriz",
            "4. Operación",
            "5. Conclusiones",
            "Complain",
            "No es impacto causal",
        ):
            assert seccion in texto
        assert sum(len(pagina.get_images()) for pagina in pdf) >= 4
        assert "\ufffd" not in texto and "\u25a0" not in texto
        for pagina in pdf:
            for bloque in pagina.get_text("blocks"):
                assert bloque[0] >= 0 and bloque[2] <= pagina.rect.width
                assert bloque[1] >= 0 and bloque[3] <= pagina.rect.height


def test_informe_falla_si_faltan_fuentes(monkeypatch, tmp_path):
    vacio = tmp_path / "fuente.json"
    vacio.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(C, "METRICS_PATH", vacio)
    monkeypatch.setattr(C, "POLICIES_PATH", vacio)
    monkeypatch.setattr(C, "SHAP_GLOBAL_PATH", tmp_path / "inexistente.json")
    with pytest.raises(FileNotFoundError, match="inexistente"):
        informe.cargar_fuentes()


@pytest.mark.skipif(
    not C.ROBUSTEZ_PATH.is_file(), reason="Integración: requiere informes generados"
)
def test_informe_falla_si_faltan_politicas_o_figuras(tmp_path):
    fuentes = informe.cargar_fuentes()
    with pytest.raises(FileNotFoundError, match="figura"):
        informe.generar_informe(fuentes, tmp_path / "sin_figuras.pdf", tmp_path)
    fuentes["politicas"]["politicas"].pop()
    with pytest.raises(ValueError, match="cinco políticas"):
        informe.generar_informe(fuentes, tmp_path / "sin_politica.pdf")
