import pytest

from deep_retention import config as C
from deep_retention.data import cargar, matriz_modelo, particionar

pytestmark = pytest.mark.skipif(not C.DATA_RAW.exists(), reason="falta data/raw")


@pytest.fixture(scope="module")
def df():
    return cargar()


def test_esquema(df):
    assert len(df) == 10_000
    assert df[C.TARGET].mean() == pytest.approx(0.2038, abs=1e-4)


def test_sin_fuga_de_datos(df):
    x = matriz_modelo(df)
    for col in C.LEAKAGE_COLS + C.UNUSED_COLS + [C.TARGET, C.ID_COL]:
        assert col not in x.columns


def test_split_estratificado_y_disjunto(df):
    s = particionar(df)
    assert sum(len(v) for v in s.values()) == len(df)
    ids = [set(v[C.ID_COL]) for v in s.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    for v in s.values():
        assert v[C.TARGET].mean() == pytest.approx(0.2038, abs=0.01)
