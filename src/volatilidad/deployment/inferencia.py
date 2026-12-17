"""Inferencia diaria: descarga los datos recientes y pronostica con los modelos exportados.

Reutiliza la misma limpieza y las mismas variables del entrenamiento, así que no hay una
segunda versión del preprocesamiento que se pueda desalinear.

Uso:

    from volatilidad.deployment import inferencia as inf
    servicio = inf.Servicio()
    servicio.pronosticar("wti")
"""

import os
import threading
import time
from pathlib import Path

import pandas as pd

from volatilidad.database import fuentes
from volatilidad.deployment import artefactos as art
from volatilidad.features.extraccion import construir_caracteristicas
from volatilidad.preprocessing import limpieza as lim

DIR_COPIAS = art.RAIZ / "data" / "despliegue"
MODELO_PRINCIPAL = "HAR-RV-OVX"
# Historia que se descarga: cubre de sobra 66 días de la variable más larga + 60 de ventana.
DIAS_HISTORIA = 730
HORAS_VIGENCIA = 6
INTENTOS = 3  # la API de la EIA rechaza conexiones de forma intermitente
ESPERA_REINTENTO = 2
# Las sesiones de los futuros terminan a las 17:00 de Nueva York; se deja una hora de margen.
HORA_CIERRE = 18
DIAS_DATO_VIEJO = 5
COLUMNAS_CIERRE = ["wti_fut_close", "brent_fut_close", "ovx_close", "vix_close"]


class ErrorDatos(RuntimeError):
    """No hay datos para pronosticar: falló la fuente y no existe una copia local."""


def ultimo_dia_cerrado(ahora=None):
    """Último día calendario cuya sesión ya terminó.

    Antes del cierre, Yahoo publica una fila parcial del día en curso (y el domingo en la
    noche, la del lunes). Usarla daría un retorno y un rango incompletos.
    """
    ahora = ahora or pd.Timestamp.now(tz="America/New_York")
    dia = ahora.tz_localize(None).normalize()
    return dia if ahora.hour >= HORA_CIERRE else dia - pd.Timedelta(days=1)


def _descargadores():
    return {
        "fred_spot": (fuentes.descargar_fred, "FRED_API_KEY"),
        "yahoo_mercado": (fuentes.descargar_yahoo, None),
        "eia_inventarios": (fuentes.descargar_eia, "EIA_API_KEY"),
    }


def _validar(nombre, df, fin):
    """Detecta descargas vacías o a medias, que algunas fuentes devuelven sin dar error."""
    if df.empty:
        raise ValueError("descarga vacía")
    if nombre == "yahoo_mercado":
        recientes = df.loc[fin - pd.Timedelta(days=10):, COLUMNAS_CIERRE]
        if recientes.isna().all().any():
            raise ValueError("falta una serie en los últimos días")


def _descargar_con_reintentos(nombre, descargar, inicio, fin):
    for intento in range(1, INTENTOS + 1):
        try:
            df = descargar(str(inicio.date()), str(fin.date())).sort_index()
            _validar(nombre, df, fin)
            return df
        except Exception:
            if intento == INTENTOS:
                raise
            time.sleep(ESPERA_REINTENTO)


def obtener_fuente(nombre, descargar, clave, fin, directorio=DIR_COPIAS):
    """Datos de una fuente hasta `fin`. Devuelve (tabla, advertencia o None).

    Reutiliza la copia local si tiene menos de HORAS_VIGENCIA horas y se bajó para el mismo
    `fin`. Si la descarga falla, usa la última copia y lo advierte.
    """
    ruta = Path(directorio) / f"{nombre}.csv"
    marca = ruta.with_suffix(".fin")  # fecha de corte con la que se descargó la copia
    existe = ruta.exists() and marca.exists()
    if existe and marca.read_text().strip() == str(fin.date()) \
            and time.time() - ruta.stat().st_mtime < HORAS_VIGENCIA * 3600:
        return _leer(ruta, fin), None
    try:
        # leer_clave pide la clave por consola; en un servicio eso lo dejaría bloqueado.
        if clave and not os.environ.get(clave):
            raise ValueError(f"falta la variable de entorno {clave}")
        inicio = fin - pd.Timedelta(days=DIAS_HISTORIA)
        df = _descargar_con_reintentos(nombre, descargar, inicio, fin)
    except Exception as e:
        # Solo se expone el tipo: el mensaje de requests incluye la URL con la API key.
        motivo = str(e) if type(e) is ValueError else type(e).__name__
        if not existe:
            raise ErrorDatos(f"{nombre}: no se pudo descargar ({motivo}) y no hay copia local"
                             ) from None
        return _leer(ruta, fin), (f"{nombre}: no se pudo actualizar ({motivo}); se usa la copia "
                                  f"descargada para el {marca.read_text().strip()}")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(".tmp")
    df.to_csv(temporal)
    temporal.replace(ruta)
    marca.write_text(str(fin.date()))
    return _leer(ruta, fin), None


def _leer(ruta, fin):
    df = pd.read_csv(ruta, index_col=0, parse_dates=True).sort_index()
    return df.loc[:fin]


def pronostico_de_tabla(tabla, modelos):
    """Pronóstico de cada modelo para la última fecha con variables completas."""
    fecha = tabla.index[-1]
    salida = {}
    for nombre, modelo in modelos.items():
        p = modelo.pronosticar(tabla)
        if p.index[-1] != fecha or p.iloc[-1].isna().any():
            raise ErrorDatos(f"{nombre}: faltan variables para pronosticar el {fecha.date()}")
        salida[nombre] = {h: round(float(v), 2) for h, v in p.iloc[-1].items()}
    return fecha, salida


class Servicio:
    """Carga los modelos una vez y responde pronósticos. Seguro para usar con varios hilos."""

    def __init__(self, dir_artefactos=art.DIR_ARTEFACTOS, dir_copias=DIR_COPIAS):
        self.modelos = {a: art.cargar_modelos(a, dir_artefactos) for a in art.ACTIVOS}
        self.dir_copias = dir_copias
        self._candado = threading.Lock()

    def datos(self, fin):
        tablas, advertencias = {}, []
        for nombre, (descargar, clave) in _descargadores().items():
            tablas[nombre], aviso = obtener_fuente(nombre, descargar, clave, fin, self.dir_copias)
            if aviso:
                advertencias.append(aviso)
        limpio = lim.limpiar(tablas["fred_spot"], tablas["yahoo_mercado"],
                             tablas["eia_inventarios"])
        return limpio, advertencias

    def pronosticar(self, activo, ahora=None):
        """Volatilidad esperada a 1, 5 y 22 días, en % anualizado.

        `vol_1d` es el valor absoluto esperado del retorno del día siguiente, no una
        desviación estándar: es menor que ella por un factor cercano a 0,8. `vol_5d` y
        `vol_22d` sí son desviaciones estándar. Las tres son las del entrenamiento.
        """
        if activo not in self.modelos:
            raise KeyError(f"Activo desconocido: {activo}. Opciones: {list(self.modelos)}")
        fin = ultimo_dia_cerrado(ahora)
        with self._candado:
            limpio, advertencias = self.datos(fin)
            tabla = construir_caracteristicas(limpio, activo, art.ACTIVOS[activo])
            if tabla.empty:
                raise ErrorDatos(f"{activo}: no hay fechas con todas las variables")
            fecha, pronosticos = pronostico_de_tabla(tabla, self.modelos[activo])
        if (fin - fecha).days > DIAS_DATO_VIEJO:
            advertencias.append(f"El último dato es del {fecha.date()}: "
                                f"{(fin - fecha).days} días de atraso")
        if pd.isna(limpio["mercado"]["ovx_close"].get(fecha)):
            advertencias.append(f"Sin OVX el {fecha.date()}: se usa su último valor publicado")
        return {
            "activo": activo,
            "fecha_dato": str(fecha.date()),
            "unidad": "% anualizado",
            "modelo_principal": MODELO_PRINCIPAL,
            "pronosticos": pronosticos,
            "advertencias": advertencias,
        }
