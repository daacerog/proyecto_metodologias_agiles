"""Limpieza de las series crudas: ventana común, valores imposibles y nulos según su origen.

Las decisiones vienen del análisis de calidad de la Fase 2:

- Las series empiezan en fechas distintas (Brent futuro el 2007-07-30, OVX el 2007-05-10).
  Se recortan a la ventana común, con lo que desaparecen los nulos del inicio.
- Los precios menores o iguales a cero (WTI, abril de 2020) se anulan, porque el logaritmo
  del retorno no está definido. En los futuros se anula el día completo (OHLC).
- Los nulos que quedan tienen dos orígenes y se tratan distinto:
  * Festivos de EE. UU., NYSE o Reino Unido: no se rellenan, porque no son datos perdidos
    sino días sin mercado.
  * Huecos de la fuente (el mercado operó, pero la fuente no publicó): si son aislados se
    interpolan (media geométrica de los dos vecinos); si son rachas de 2 o más días se
    completan con el otro instrumento del mismo crudo (spot <-> futuro).
"""

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ACTIVOS_OHLC = ["wti_fut", "brent_fut", "ovx", "vix"]
OHLC = ["open", "high", "low", "close"]

# (columna, tabla, columna de respaldo para rachas largas)
TAREAS_NULOS = [
    ("wti_spot", "spot", ("mercado", "wti_fut_close")),
    ("brent_spot", "spot", ("mercado", "brent_fut_close")),
    ("wti_fut_close", "mercado", ("spot", "wti_spot")),
    ("brent_fut_close", "mercado", ("spot", "brent_spot")),
    ("ovx_close", "mercado", None),
    ("vix_close", "mercado", None),
]


def leer_crudos(cache_dir, fecha_inicio, fecha_fin):
    """Lee los tres CSV que deja `scripts/data_acquisition/main.py`."""
    cache_dir = Path(cache_dir)

    def leer(nombre):
        ruta = cache_dir / f"{nombre}_{fecha_inicio}_{fecha_fin}.csv"
        if not ruta.exists():
            raise FileNotFoundError(
                f"No existe {ruta}. Ejecute primero: python scripts/data_acquisition/main.py"
            )
        return pd.read_csv(ruta, index_col=0, parse_dates=True).sort_index()

    return leer("fred_spot"), leer("yahoo_mercado"), leer("eia_inventarios")


def inicio_ventana_comun(*tablas_diarias):
    """Primera fecha en la que todas las columnas de las tablas diarias ya tienen datos."""
    return max(df.apply(lambda s: s.first_valid_index()).max() for df in tablas_diarias)


def dias_no_positivos(spot, mercado):
    """Fechas con algún precio <= 0, por columna de cierre (las que se anulan)."""
    dias = {col: spot.index[spot[col] <= 0] for col in spot.columns}
    for activo in ACTIVOS_OHLC:
        cols = [f"{activo}_{x}" for x in OHLC]
        dias[f"{activo}_close"] = mercado.index[(mercado[cols] <= 0).any(axis=1)]
    return dias


def anular_no_positivos(spot, mercado, dias):
    """Copia de las tablas con los precios <= 0 convertidos en nulos."""
    spot, mercado = spot.copy(), mercado.copy()
    for col in spot.columns:
        spot.loc[spot.index.isin(dias[col]), col] = np.nan
    for activo in ACTIVOS_OHLC:
        cols = [f"{activo}_{x}" for x in OHLC]
        mercado.loc[mercado.index.isin(dias[f"{activo}_close"]), cols] = np.nan
    return spot, mercado


def inconsistencias_ohlc(mercado, tolerancia=1e-4):
    """Días en que la apertura o el cierre quedan fuera del rango [mínimo, máximo] del día.

    No se anulan: en Brent el cierre de Yahoo es el precio de liquidación, que puede quedar
    fuera del rango negociado. Se usan para corregir el rango diario (ver `preparacion.py`).
    """
    filas = {}
    for activo in ACTIVOS_OHLC:
        o, h, l, c = (mercado[f"{activo}_{x}"] for x in OHLC)
        fuera = (
            (h < l)
            | (c > h * (1 + tolerancia)) | (c < l * (1 - tolerancia))
            | (o > h * (1 + tolerancia)) | (o < l * (1 - tolerancia))
        )
        filas[activo] = {
            "dias": int(fuera.sum()),
            "primero": fuera[fuera].index.min(),
            "ultimo": fuera[fuera].index.max(),
        }
    return pd.DataFrame(filas).T


class CalendarioFestivos:
    """Festivos de EE. UU. (federales y NYSE, que incluye Viernes Santo) y de Inglaterra."""

    def __init__(self, años):
        años = list(años)
        self._dias = set()
        for cal in (holidays.US(years=años), holidays.NYSE(years=años),
                    holidays.UK(years=años, subdiv="ENG")):
            self._dias.update(cal.keys())

    def mascara(self, indice):
        return pd.Series([d.date() in self._dias for d in indice], index=indice)


def tratar_nulos(serie, festivo, anulado, respaldo=None):
    """Trata los nulos de una serie de precios según su origen.

    Devuelve la serie tratada, una marca por fecha ("", "interpolado" o "respaldo") y un
    conteo de cada caso.
    """
    s = serie.copy()
    nulo = s.isna()
    hueco = nulo & ~festivo & ~anulado

    grupo = hueco.ne(hueco.shift(fill_value=False)).cumsum()
    largo = hueco.astype(int).groupby(grupo).transform("sum")
    aislado = hueco & (largo == 1)
    racha = hueco & (largo >= 2)

    previo, siguiente = s.shift(1), s.shift(-1)
    interpolar = aislado & previo.notna() & siguiente.notna()
    # Interpolación lineal en log-precio: para un día es la media geométrica de los vecinos.
    s[interpolar] = np.exp((np.log(previo[interpolar]) + np.log(siguiente[interpolar])) / 2)

    usar_respaldo = pd.Series(False, index=s.index)
    if respaldo is not None:
        resp = respaldo.reindex(s.index)
        usar_respaldo = racha & resp.notna()
        s[usar_respaldo] = resp[usar_respaldo]

    marca = pd.Series("", index=s.index)
    marca[interpolar] = "interpolado"
    marca[usar_respaldo] = "respaldo"

    conteo = {
        "nulos_antes": int(nulo.sum()),
        "anulados": int((nulo & anulado).sum()),
        "festivos": int((nulo & festivo & ~anulado).sum()),
        "huecos_fuente": int(hueco.sum()),
        "interpolados": int(interpolar.sum()),
        "con_respaldo": int(usar_respaldo.sum()),
        "nulos_despues": int(s.isna().sum()),
    }
    return s, marca, conteo


def limpiar(spot, mercado, inventarios):
    """Aplica toda la limpieza. Devuelve un diccionario con las tablas limpias y los reportes."""
    inicio = inicio_ventana_comun(spot, mercado)
    spot_l = spot.loc[inicio:]
    mercado_l = mercado.loc[inicio:]
    inventarios_c = inventarios.loc[inicio:].copy()

    no_positivos = dias_no_positivos(spot_l, mercado_l)
    spot_l, mercado_l = anular_no_positivos(spot_l, mercado_l, no_positivos)

    años = range(inicio.year, max(spot_l.index.max(), mercado_l.index.max()).year + 1)
    calendario = CalendarioFestivos(años)
    tablas_l = {"spot": spot_l, "mercado": mercado_l}
    tablas_c = {"spot": spot_l.copy(), "mercado": mercado_l.copy()}

    marcas, resumen = {}, {}
    for col, tabla, respaldo in TAREAS_NULOS:
        df = tablas_l[tabla]
        resp = tablas_l[respaldo[0]][respaldo[1]] if respaldo else None
        festivo = calendario.mascara(df.index)
        anulado = pd.Series(df.index.isin(no_positivos[col]), index=df.index)
        tablas_c[tabla][col], marcas[col], resumen[col] = tratar_nulos(df[col], festivo, anulado, resp)

    return {
        "inicio_comun": inicio,
        "spot": tablas_c["spot"],
        "mercado": tablas_c["mercado"],
        "inventarios": inventarios_c,
        "no_positivos": {k: v for k, v in no_positivos.items() if len(v)},
        "inconsistencias_ohlc": inconsistencias_ohlc(mercado_l),
        "marcas": pd.DataFrame(marcas).fillna(""),
        "resumen_nulos": pd.DataFrame(resumen).T,
    }
