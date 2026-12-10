"""Conjuntos listos para los modelos a partir de las características seleccionadas.

Es el punto de entrada común para todos los modelos de la fase 3: así todos usan las mismas
variables, la misma partición, el mismo escalado (ajustado solo con entrenamiento) y las
mismas fechas.

Uso:

    from volatilidad.features import conjuntos as cj
    tabla = cj.cargar_caracteristicas("wti")
    variables = cj.cargar_seleccion("wti")
    datos = cj.preparar(tabla, variables, largo=60, rezagos=5)
    datos["entrenamiento"]["X_sec"]    # (n, 60, n_variables) para GRU, TCN, Transformer
    datos["entrenamiento"]["X_plano"]  # (n, 5 * n_variables) para el MLP
    datos["entrenamiento"]["Y_log"]    # (n, 3) objetivo en escala log(1 + vol)
    datos["entrenamiento"]["Y"]        # DataFrame (n, 3) en % anualizado, indexado por fecha
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from volatilidad.features.extraccion import OBJETIVOS
from volatilidad.preprocessing import preparacion as prep

RAIZ = Path(__file__).resolve().parents[3]
DIR_PROCESADOS = RAIZ / "data" / "processed"
BLOQUES = ("entrenamiento", "validacion", "prueba")


def cargar_caracteristicas(activo, directorio=DIR_PROCESADOS):
    """Tabla de características, objetivos y bloque (la deja scripts/features/main.py)."""
    return pd.read_csv(Path(directorio) / f"caracteristicas_{activo}.csv",
                       index_col="fecha", parse_dates=True)


def cargar_seleccion(activo, directorio=DIR_PROCESADOS):
    """Lista de variables seleccionadas para el activo."""
    with open(Path(directorio) / f"seleccion_{activo}.json", encoding="utf-8") as f:
        return json.load(f)["seleccionadas"]


def a_volatilidad(salida_log, fechas):
    """Salida de un modelo en escala log(1 + vol) a volatilidad en % anualizado."""
    return pd.DataFrame(np.expm1(np.asarray(salida_log)).clip(min=0),
                        index=pd.DatetimeIndex(fechas), columns=OBJETIVOS)


def aplanar_rezagos(X_sec, rezagos):
    """Toma los últimos `rezagos` días de cada ventana y los pone en un solo vector."""
    return X_sec[:, -rezagos:, :].reshape(len(X_sec), -1)


def preparar(tabla, variables, largo=60, rezagos=5):
    """Escala las variables y arma ventanas y vectores planos para cada bloque.

    Las ventanas son las mismas para todos los modelos: una fecha entra en un bloque solo si
    tiene `largo` días de historia y objetivo completo. El MLP usa los últimos `rezagos` días
    de esas mismas ventanas, de modo que todos los modelos se evalúan en las mismas fechas.
    """
    X = tabla[variables].dropna()
    Y = tabla[OBJETIVOS]
    pre = prep.Preprocesador().ajustar(X[tabla.loc[X.index, "bloque"] == "entrenamiento"])
    Xs = pre.transformar(X)

    datos = {"variables": list(variables), "preprocesador": pre}
    for b in BLOQUES:
        fechas = tabla.index[tabla["bloque"] == b]
        W, _, f = prep.crear_ventanas(Xs, Y, fechas, largo)
        datos[b] = {
            "X_sec": W,
            "X_plano": aplanar_rezagos(W, rezagos),
            "Y_log": np.log1p(Y.loc[f].to_numpy(dtype=np.float32)),
            "Y": Y.loc[f],
            "fechas": f,
        }
    return datos
