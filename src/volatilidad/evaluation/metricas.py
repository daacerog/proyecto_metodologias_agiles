"""Métricas de error, prueba de Diebold-Mariano y análisis por régimen de mercado.

Todos los modelos (econométricos y de Deep Learning) se evalúan con estas mismas funciones,
sobre las mismas fechas, para que la comparación sea justa.

Métricas, por horizonte (vol_1d, vol_5d, vol_22d):

- MAE y RMSE en % anualizado: el error en las unidades que usa la mesa de riesgo. El RMSE
  castiga más los errores grandes, que ocurren en los picos.
- RMSE_log: RMSE en escala log(1 + vol), la escala de entrenamiento de las redes. Pesa menos
  los picos extremos.
- QLIKE: pérdida estándar para pronósticos de volatilidad (Patton, 2011). Es robusta al
  ruido del objetivo realizado y castiga más subestimar que sobreestimar, que es el error
  más caro para la mesa (límite de pérdida corto).
"""

import numpy as np
import pandas as pd
from scipy import stats

OBJETIVOS = ["vol_1d", "vol_5d", "vol_22d"]
HORIZONTE_DIAS = {"vol_1d": 1, "vol_5d": 5, "vol_22d": 22}
METRICAS = ["MAE", "RMSE", "RMSE_log", "QLIKE"]
PISO = 1e-6  # Evita dividir por 0 si un modelo pronostica volatilidad nula


# ---------------------------------------------------------------------------
# Pérdidas por observación (sirven para las métricas y para Diebold-Mariano)
# ---------------------------------------------------------------------------

def perdida(y_real, y_pred, metrica):
    """Pérdida de cada observación. Para QLIKE, las fechas con volatilidad realizada 0
    (retorno exactamente 0, solo a 1 día) quedan nulas: el logaritmo no está definido. Son
    las mismas fechas para todos los modelos, así que la comparación no se altera.
    """
    y = np.asarray(y_real, dtype=float)
    p = np.maximum(np.asarray(y_pred, dtype=float), PISO)
    if metrica in ("MAE",):
        return np.abs(y - p)
    if metrica in ("RMSE", "MSE"):
        return (y - p) ** 2
    if metrica in ("RMSE_log", "MSE_log"):
        return (np.log1p(y) - np.log1p(p)) ** 2
    if metrica == "QLIKE":
        with np.errstate(divide="ignore", invalid="ignore"):
            razon = (y / p) ** 2
            q = razon - np.log(razon) - 1
        return np.where(y > 0, q, np.nan)
    raise ValueError(f"Métrica desconocida: {metrica}")


def metrica(y_real, y_pred, nombre):
    l = perdida(y_real, y_pred, nombre)
    m = np.nanmean(l)
    return float(np.sqrt(m)) if nombre.startswith("RMSE") else float(m)


# ---------------------------------------------------------------------------
# Tablas de comparación
# ---------------------------------------------------------------------------

def alinear(y_real, predicciones):
    """Deja todos los pronósticos y el objetivo en las fechas que tienen todos en común."""
    fechas = y_real.dropna().index
    for p in predicciones.values():
        fechas = fechas.intersection(p.dropna().index)
    return y_real.loc[fechas], {n: p.loc[fechas] for n, p in predicciones.items()}


def tabla_metricas(y_real, predicciones, metricas=METRICAS):
    """Métricas de cada modelo por horizonte.

    `y_real`: DataFrame con vol_1d, vol_5d, vol_22d (en % anualizado) indexado por fecha.
    `predicciones`: {nombre_modelo: DataFrame con las mismas columnas}.
    Devuelve un DataFrame con una fila por modelo y columnas (métrica, horizonte).
    """
    y_real, predicciones = alinear(y_real, predicciones)
    filas = {}
    for nombre, p in predicciones.items():
        filas[nombre] = {(m, h): metrica(y_real[h], p[h], m)
                         for m in metricas for h in OBJETIVOS}
    tabla = pd.DataFrame(filas).T
    tabla.columns = pd.MultiIndex.from_tuples(tabla.columns, names=["metrica", "horizonte"])
    return tabla


def mejora_porcentual(tabla, referencia):
    """Reducción porcentual del error de cada modelo frente a `referencia` (positiva = mejor)."""
    return (1 - tabla / tabla.loc[referencia]) * 100


# ---------------------------------------------------------------------------
# Prueba de Diebold-Mariano
# ---------------------------------------------------------------------------

def diebold_mariano(perdida_1, perdida_2, h=1):
    """Prueba de Diebold-Mariano con la corrección de Harvey, Leybourne y Newbold (1997).

    H0: los dos pronósticos tienen la misma pérdida esperada. d_t = perdida_1 - perdida_2,
    así que un estadístico negativo indica que el modelo 1 tiene menor pérdida.

    La varianza de la media de d usa Newey-West con h - 1 rezagos, porque los objetivos a
    5 y 22 días se traslapan y sus errores están autocorrelacionados.
    Devuelve (estadístico, valor p a dos colas).
    """
    d = np.asarray(perdida_1, dtype=float) - np.asarray(perdida_2, dtype=float)
    d = d[~np.isnan(d)]
    T = len(d)
    dc = d - d.mean()
    var = np.sum(dc ** 2) / T
    for k in range(1, h):
        var += 2 * (1 - k / h) * np.sum(dc[k:] * dc[:-k]) / T
    if var <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var / T)
    dm *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * stats.t.sf(abs(dm), df=T - 1)
    return float(dm), float(p)


def tabla_diebold_mariano(y_real, predicciones, referencia, metrica_dm="QLIKE"):
    """Diebold-Mariano de cada modelo frente a `referencia`, por horizonte.

    Estadístico negativo y p < 0,05: el modelo es significativamente mejor que la referencia.
    """
    y_real, predicciones = alinear(y_real, predicciones)
    base = predicciones[referencia]
    filas = []
    for nombre, p in predicciones.items():
        if nombre == referencia:
            continue
        for h in OBJETIVOS:
            dm, pv = diebold_mariano(perdida(y_real[h], p[h], metrica_dm),
                                     perdida(y_real[h], base[h], metrica_dm),
                                     HORIZONTE_DIAS[h])
            filas.append({"modelo": nombre, "horizonte": h, "estadistico": dm, "p_valor": pv,
                          "conclusion": conclusion_dm(dm, pv)})
    return pd.DataFrame(filas)


def conclusion_dm(dm, p, alfa=0.05):
    if np.isnan(p) or p >= alfa:
        return "sin diferencia"
    return "mejor" if dm < 0 else "peor"


# ---------------------------------------------------------------------------
# Régimen de mercado
# ---------------------------------------------------------------------------

def regimen(log_ovx, log_ovx_entrenamiento, percentil=0.75):
    """Clasifica cada fecha en "calma" o "turbulencia" con información disponible en t.

    Es turbulencia si el OVX del día está por encima del percentil `percentil` de
    entrenamiento. Se usa el OVX (y no la volatilidad realizada futura) para que el régimen
    se conozca al momento de pronosticar, como le pasaría a la mesa de riesgo.
    """
    umbral = np.quantile(log_ovx_entrenamiento.dropna(), percentil)
    return pd.Series(np.where(log_ovx > umbral, "turbulencia", "calma"), index=log_ovx.index,
                     name="regimen")


def tabla_por_regimen(y_real, predicciones, regimenes, metricas=("RMSE_log", "QLIKE")):
    """Métricas de cada modelo dentro de cada régimen."""
    y_real, predicciones = alinear(y_real, predicciones)
    r = regimenes.reindex(y_real.index)
    partes = {}
    for nombre_regimen in ("calma", "turbulencia"):
        fechas = r.index[r == nombre_regimen]
        if len(fechas) == 0:
            continue
        partes[f"{nombre_regimen} (n={len(fechas)})"] = tabla_metricas(
            y_real.loc[fechas], {n: p.loc[fechas] for n, p in predicciones.items()}, metricas)
    return pd.concat(partes, names=["regimen", "modelo"])
