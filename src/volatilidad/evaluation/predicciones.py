"""Guardado y lectura de los pronósticos de cada modelo.

Cada modelo (econométrico o de Deep Learning) deja sus pronósticos de validación y prueba en
data/predicciones/<activo>/<modelo>.csv, con las columnas fecha, bloque, vol_1d, vol_5d y
vol_22d en % anualizado. Así scripts/evaluation/main.py compara todos los modelos con el
mismo código, sin importar cómo se entrenaron.
"""

from pathlib import Path

import pandas as pd

from volatilidad.evaluation.metricas import OBJETIVOS

RAIZ = Path(__file__).resolve().parents[3]
DIR_PREDICCIONES = RAIZ / "data" / "predicciones"


def guardar(predicciones_por_bloque, activo, modelo, directorio=DIR_PREDICCIONES):
    """`predicciones_por_bloque`: {"validacion": DataFrame, "prueba": DataFrame}."""
    partes = []
    for bloque, p in predicciones_por_bloque.items():
        p = p[OBJETIVOS].copy()
        p.insert(0, "bloque", bloque)
        partes.append(p)
    ruta = Path(directorio) / activo / f"{modelo}.csv"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(partes).to_csv(ruta, index_label="fecha")
    return ruta


def cargar(activo, bloque, directorio=DIR_PREDICCIONES):
    """{modelo: DataFrame} con los pronósticos de un bloque, para todos los modelos guardados."""
    salida = {}
    for ruta in sorted((Path(directorio) / activo).glob("*.csv")):
        p = pd.read_csv(ruta, index_col="fecha", parse_dates=True)
        salida[ruta.stem] = p.loc[p["bloque"] == bloque, OBJETIVOS]
    return salida
