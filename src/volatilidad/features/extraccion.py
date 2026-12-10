"""Extracción de características candidatas para el pronóstico de volatilidad.

Parte de las 9 variables de la fase 2 (`preparacion.construir_variables`) y les agrega
6 variables derivadas, cada una motivada por un hecho conocido de la volatilidad:

| Variable        | Idea                                                                 |
|-----------------|----------------------------------------------------------------------|
| ret_neg         | Efecto apalancamiento: las caídas suben más la volatilidad que las subidas. |
| vpas_66d        | Memoria larga (el EDA encontró autocorrelación significativa hasta 60 días); completa el HAR diario/semanal/mensual con un componente trimestral. |
| vpark_5d        | Volatilidad de Parkinson a 5 días: usa máximo y mínimo, más eficiente que la de cierre a cierre. |
| vpark_22d       | Igual, a 22 días.                                                    |
| prima_vol       | Prima de volatilidad: log(OVX) - log(vol. realizada a 22 días). Si la implícita está muy por encima de la realizada, el mercado espera más turbulencia. |
| d_log_ovx_5d    | Cambio de log(OVX) en 5 días: la dirección en que se mueve la expectativa. |

Todas se calculan con información disponible al cierre del día t.
"""

import numpy as np
import pandas as pd

from volatilidad.preprocessing import preparacion as prep

ANUAL = prep.ANUAL
VARIABLES_BASE = ["ret", "ret_abs", "vpas_5d", "vpas_22d", "rango", "log_ovx", "log_vix",
                  "inv_cambio", "dias_sin_mercado"]
VARIABLES_NUEVAS = ["ret_neg", "vpas_66d", "vpark_5d", "vpark_22d", "prima_vol", "d_log_ovx_5d"]
OBJETIVOS = [f"vol_{h}d" for h in prep.HORIZONTES]


def parkinson(rango_anualizado, ventana):
    """Volatilidad de Parkinson sobre `ventana` días, anualizada en %.

    sigma^2 = promedio(ln(H/L)^2) / (4 ln 2). `rango_anualizado` es ln(H/L) * ANUAL, como lo
    deja `construir_variables`, así que la anualización ya viene incluida.
    """
    return np.sqrt((rango_anualizado ** 2).rolling(ventana).mean() / (4 * np.log(2)))


def variables_derivadas(X, retornos):
    """Las 6 variables nuevas a partir de las 9 de la fase 2 y de los retornos."""
    r = retornos.reindex(X.index)
    return pd.DataFrame({
        "ret_neg": X["ret"].clip(upper=0),
        "vpas_66d": r.rolling(66).std() * ANUAL,
        "vpark_5d": parkinson(X["rango"], 5),
        "vpark_22d": parkinson(X["rango"], 22),
        "prima_vol": X["log_ovx"] - np.log(X["vpas_22d"]),
        "d_log_ovx_5d": X["log_ovx"].diff(5),
    }, index=X.index)


def construir_caracteristicas(limpio, nombre, activo):
    """Tabla con todas las características candidatas, el objetivo y el bloque de cada fecha.

    - Las filas son todos los días de mercado con las variables base completas, aunque su
      objetivo sea nulo (alrededor de abril de 2020 en WTI). Así las ventanas de entrada no
      tienen huecos.
    - `bloque` sale de la misma partición de la fase 2, aplicada a las fechas que tienen
      variables y objetivo; las demás quedan con bloque nulo y no se usan como muestra.
    - Los objetivos se renombran a vol_1d, vol_5d, vol_22d (sin el prefijo del activo).
    """
    mercado, inventarios = limpio["mercado"], limpio["inventarios"]
    anulados = limpio["no_positivos"].get(f"{activo}_close", [])

    retornos = prep.retornos_log(mercado[f"{activo}_close"], anulados)
    Y = prep.construir_objetivos(retornos, nombre)
    Y.columns = OBJETIVOS
    X = prep.construir_variables(mercado, inventarios, retornos, activo).dropna()
    X = X.join(variables_derivadas(X, retornos))

    # La partición usa las mismas fechas que la fase 2 (variables base y objetivo completos).
    # Las variables nuevas pueden tener nulos propios (vpas_66d tarda 66 días en arrancar y
    # en reponerse tras abril de 2020); cada modelo descarta solo los de las que usa.
    con_objetivo = X[VARIABLES_BASE].join(Y).dropna().index
    tabla = X.join(Y)
    tabla["bloque"] = prep.particion_temporal(con_objetivo)
    return tabla
