"""Pruebas del despliegue. No usan internet: las fuentes son sintéticas.

Las que comparan con los datos reales se omiten si no existe data/processed.

    pip install -e ".[dev]"
    pytest
"""

import numpy as np
import pandas as pd
import pytest

from volatilidad.deployment import artefactos as art
from volatilidad.deployment import inferencia as inf
from volatilidad.features import conjuntos as cj
from volatilidad.features.extraccion import construir_caracteristicas
from volatilidad.models import econometricos as eco
from volatilidad.preprocessing import limpieza as lim

NY = "America/New_York"
AHORA = pd.Timestamp("2026-12-16 20:00", tz=NY)
VARIABLES = ["log_ovx", "vpark_22d", "vpark_5d", "rango", "vpas_66d", "prima_vol"]


@pytest.fixture
def fuentes_falsas(monkeypatch):
    """Fuentes sintéticas; devuelve el conjunto de las que deben fallar."""
    fallan = set()
    dias = pd.bdate_range("2024-01-01", "2026-12-18", name="fecha")
    rng = np.random.default_rng(0)
    mercado = {}
    for serie, nivel, sigma in (("wti_fut", 75, 0.02), ("brent_fut", 80, 0.02),
                                ("ovx", 38, 0.01), ("vix", 18, 0.01)):
        cierre = nivel * np.exp(np.cumsum(rng.normal(0, sigma, len(dias))) * 0.3)
        mercado |= {f"{serie}_open": cierre, f"{serie}_high": cierre * 1.01,
                    f"{serie}_low": cierre * 0.99, f"{serie}_close": cierre}
    mercado = pd.DataFrame(mercado, index=dias)
    spot = pd.DataFrame({"wti_spot": mercado["wti_fut_close"],
                         "brent_spot": mercado["brent_fut_close"]})
    viernes = pd.date_range("2024-01-05", "2026-12-11", freq="W-FRI", name="fecha")
    inventarios = pd.DataFrame({"inv_crudo": 4e5 + rng.normal(0, 3e3, len(viernes))},
                               index=viernes)

    def fuente(nombre, df):
        def descargar(inicio, fin):
            if nombre in fallan:
                raise ConnectionError("https://api?api_key=SECRETO")
            return df.loc[inicio:fin]
        return descargar, None

    monkeypatch.setattr(inf, "_descargadores", lambda: {
        "fred_spot": fuente("fred_spot", spot),
        "yahoo_mercado": fuente("yahoo_mercado", mercado),
        "eia_inventarios": fuente("eia_inventarios", inventarios)})
    monkeypatch.setattr(inf, "ESPERA_REINTENTO", 0)
    return fallan


@pytest.fixture
def servicio(fuentes_falsas, tmp_path):
    """Servicio solo con el HAR versionado, para no cargar TensorFlow en cada prueba."""
    for activo in art.ACTIVOS:
        art.escribir_json(tmp_path / "art" / activo / "har.json",
                          art.leer_json(art.DIR_ARTEFACTOS / activo / "har.json"))
    return inf.Servicio(tmp_path / "art", tmp_path / "copias")


@pytest.mark.parametrize("ahora, esperado", [
    ("2026-12-16 12:00", "2026-12-15"),  # sesión en curso: no se usa
    ("2026-12-16 18:00", "2026-12-16"),
    ("2026-12-20 20:00", "2026-12-20"),  # domingo: la fila del lunes queda fuera
])
def test_ultimo_dia_cerrado(ahora, esperado):
    assert str(inf.ultimo_dia_cerrado(pd.Timestamp(ahora, tz=NY)).date()) == esperado


@pytest.mark.parametrize("activo", list(art.ACTIVOS))
def test_pronostico_completo(servicio, activo):
    r = servicio.pronosticar(activo, AHORA)
    assert r["fecha_dato"] == "2026-12-16"
    assert r["advertencias"] == []
    p = r["pronosticos"][r["modelo_principal"]]
    assert list(p) == eco.OBJETIVOS
    assert all(0 < v < 300 for v in p.values())


def test_fuente_caida_usa_la_copia_y_no_filtra_la_clave(servicio, fuentes_falsas):
    servicio.pronosticar("wti", pd.Timestamp("2026-12-15 20:00", tz=NY))
    fuentes_falsas.add("yahoo_mercado")
    r = servicio.pronosticar("wti", AHORA)
    assert r["fecha_dato"] == "2026-12-15"
    assert "yahoo_mercado" in r["advertencias"][0]
    assert "SECRETO" not in str(r)


def test_fuente_caida_sin_copia(servicio, fuentes_falsas):
    fuentes_falsas.add("eia_inventarios")
    with pytest.raises(inf.ErrorDatos) as e:
        servicio.pronosticar("wti", AHORA)
    assert "SECRETO" not in str(e.value)


def test_falta_clave(tmp_path, monkeypatch):
    monkeypatch.delenv("EIA_API_KEY", raising=False)
    with pytest.raises(inf.ErrorDatos, match="EIA_API_KEY"):
        inf.obtener_fuente("eia_inventarios", None, "EIA_API_KEY",
                           pd.Timestamp("2026-12-16"), tmp_path)


def test_gru_exportada_reproduce_el_conjunto_original(tmp_path):
    """Guardar y cargar la GRU (red sin entrenar) da lo mismo que `Conjunto` en la fase 3."""
    rd = pytest.importorskip("volatilidad.models.redes")
    rng = np.random.default_rng(1)
    dias = pd.bdate_range("2017-01-02", periods=1500)
    tabla = pd.DataFrame(rng.normal(3, 1, (1500, 6)), index=dias, columns=VARIABLES)
    for h in eco.OBJETIVOS:
        tabla[h] = rng.uniform(10, 60, 1500)
    tabla["bloque"] = np.repeat(["entrenamiento", "validacion", "prueba"], 500)

    datos = cj.preparar(tabla, VARIABLES, 60)
    rd.fijar_semilla(0)
    redes = [rd.construir_recurrente((60, 6), unidades=8) for _ in range(2)]
    original = rd.Conjunto(redes, "X_sec").ajustar_smearing(datos)
    nombres = [f"GRU_semilla{i}.keras" for i in range(2)]
    for red, n in zip(redes, nombres):
        red.save(tmp_path / n)
    art.escribir_json(tmp_path / "gru.json", {
        "variables": VARIABLES, "largo_ventana": 60, "pesos": nombres,
        "smearing": dict(zip(eco.OBJETIVOS, map(float, original.smearing_))),
        "preprocesador": datos["preprocesador"].a_dict()})

    cargada = art.GRUDesplegada(tmp_path).pronosticar(tabla, n=500)
    pd.testing.assert_frame_equal(cargada, original.pronosticar(datos["prueba"]),
                                  check_freq=False, check_dtype=False, rtol=1e-4)


# ---------------------------------------------------------------------------
# Con los datos reales del proyecto
# ---------------------------------------------------------------------------

con_datos = pytest.mark.skipif(not (cj.DIR_PROCESADOS / "caracteristicas_wti.csv").exists(),
                               reason="requiere data/processed")


@con_datos
@pytest.mark.parametrize("activo", list(art.ACTIVOS))
def test_har_exportado_reproduce_la_linea_base(activo):
    tabla = cj.cargar_caracteristicas(activo)
    ent = tabla[tabla["bloque"] == "entrenamiento"]
    prueba = tabla[tabla["bloque"] == "prueba"]
    original = eco.HAR(con_ovx=True).ajustar(ent).pronosticar(prueba)
    har = art.HARDesplegado(art.leer_json(art.DIR_ARTEFACTOS / activo / "har.json"))
    pd.testing.assert_frame_equal(har.pronosticar(prueba), original)


@con_datos
@pytest.mark.parametrize("activo, serie", list(art.ACTIVOS.items()))
def test_historia_corta_da_las_mismas_variables(activo, serie):
    """Bajar solo DIAS_HISTORIA no cambia las variables frente a la historia desde 2007."""
    completa = cj.cargar_caracteristicas(activo)
    fin = completa.index[-1]
    crudos = lim.leer_crudos(cj.RAIZ / "data" / "raw", "2007-01-01", str(fin.date()))
    inicio = fin - pd.Timedelta(days=inf.DIAS_HISTORIA)
    corta = construir_caracteristicas(lim.limpiar(*(t.loc[inicio:] for t in crudos)),
                                      activo, serie)
    cols = sorted({*VARIABLES, "log_vix", "ret_abs", "vpas_5d", "vpas_22d"})
    pd.testing.assert_frame_equal(corta[cols].tail(130), completa[cols].tail(130),
                                  check_freq=False)
