"""Preparación de los datos para el modelado: objetivo, variables de entrada, partición
temporal, recorte de extremos, escalado y ventanas de entrada.

Todo lo que "aprende" de los datos (límites de recorte, media y desviación del escalado)
se ajusta solo con el bloque de entrenamiento, para que no haya fuga de información
desde validación o prueba.
"""

import json

import numpy as np
import pandas as pd

ANUAL = np.sqrt(252) * 100  # Anualización de una desviación diaria, en %
HORIZONTES = (1, 5, 22)
H_MAX = max(HORIZONTES)

CORTE_ENTRENAMIENTO = "2018-12-31"
CORTE_VALIDACION = "2021-12-31"


# ---------------------------------------------------------------------------
# Objetivo
# ---------------------------------------------------------------------------

def retornos_log(precios, dias_invalidos=()):
    """Retornos logarítmicos sobre los días con precio.

    El retorno del primer día con precio después de un día anulado (precio <= 0) se deja
    nulo, porque abarcaría varios días y mezclaría el evento anómalo con un día normal.
    """
    p = precios.dropna()
    r = np.log(p).diff()
    invalidos = pd.DatetimeIndex(dias_invalidos)
    if len(invalidos):
        posteriores = {p.index[p.index > d].min() for d in invalidos}
        r.loc[r.index.isin(list(posteriores))] = np.nan
    return r


def volatilidad_futura(retornos, horizonte):
    """Volatilidad realizada de los `horizonte` días siguientes a cada fecha, en % anualizado.

    - 1 día: valor absoluto del retorno del día siguiente.
    - 5 y 22 días: desviación estándar de los retornos de los días siguientes.
    Si alguno de esos retornos es nulo, el objetivo queda nulo.
    """
    if horizonte == 1:
        return retornos.abs().shift(-1) * ANUAL
    adelante = retornos.rolling(horizonte, min_periods=horizonte).std()
    return adelante.shift(-horizonte) * ANUAL


def construir_objetivos(retornos, prefijo):
    return pd.DataFrame({
        f"{prefijo}_vol_{h}d": volatilidad_futura(retornos, h) for h in HORIZONTES
    })


# ---------------------------------------------------------------------------
# Variables de entrada
# ---------------------------------------------------------------------------

def rango_diario(mercado, activo):
    """Rango del día en logaritmo, ln(máximo / mínimo), corregido con apertura y cierre.

    Si la apertura o el cierre quedan fuera de [mínimo, máximo] (pasa en Brent, cuyo cierre
    es el precio de liquidación), el rango se amplía para incluirlos.

    Si apertura, máximo, mínimo y cierre son iguales (Brent 2008-2019: la fuente solo
    publicó el precio de liquidación), el rango no es real y se devuelve nulo.
    """
    cols = [f"{activo}_{x}" for x in ("open", "high", "low", "close")]
    m = mercado[cols]
    alto, bajo = m.max(axis=1, skipna=False), m.min(axis=1, skipna=False)
    return np.log(alto / bajo).where(alto > bajo)


def construir_variables(mercado, inventarios, retornos, activo):
    """Variables de entrada del día t, todas conocidas al cierre de t.

    - ret: retorno logarítmico del día, en %.
    - ret_abs: valor absoluto del retorno, anualizado.
    - vpas_5d, vpas_22d: volatilidad realizada pasada a 5 y 22 días, anualizada.
    - rango: rango del día ln(máx/mín), anualizado. Si falta el OHLC (días completados con
      el spot) o es plano (O=H=L=C), se usa |ret| como aproximación.
    - log_ovx, log_vix: volatilidad implícita en logaritmo (reduce la cola derecha).
    - inv_cambio: cambio logarítmico semanal de inventarios, disponible desde el jueves
      siguiente al viernes que mide (rezago de publicación de la EIA).
    - dias_sin_mercado: días calendario desde la observación anterior (festivos y fines de
      semana); los festivos no se rellenan y esta variable los representa.
    """
    idx = retornos.index
    r = retornos

    rango = rango_diario(mercado, activo).reindex(idx)
    rango = rango.fillna(r.abs()) * ANUAL

    inv = inventarios["inv_crudo"].copy()
    inv.index = inv.index + pd.Timedelta(days=6)
    inv_cambio = np.log(inv).diff().reindex(idx, method="ffill")

    return pd.DataFrame({
        "ret": r * 100,
        "ret_abs": r.abs() * ANUAL,
        "vpas_5d": r.rolling(5).std() * ANUAL,
        "vpas_22d": r.rolling(22).std() * ANUAL,
        "rango": rango,
        "log_ovx": np.log(mercado["ovx_close"].reindex(idx).ffill()),
        "log_vix": np.log(mercado["vix_close"].reindex(idx).ffill()),
        "inv_cambio": inv_cambio,
        "dias_sin_mercado": idx.to_series().diff().dt.days,
    }, index=idx)


# ---------------------------------------------------------------------------
# Partición temporal
# ---------------------------------------------------------------------------

def particion_temporal(indice, corte_ent=CORTE_ENTRENAMIENTO, corte_val=CORTE_VALIDACION,
                       purga=H_MAX):
    """Etiqueta cada fecha como entrenamiento, validación o prueba, en orden cronológico.

    Las últimas `purga` fechas de entrenamiento y de validación se marcan como "purga":
    su objetivo a 22 días usa retornos del bloque siguiente y producirían fuga de información.
    """
    idx = pd.DatetimeIndex(indice)
    bloque = pd.Series("prueba", index=idx)
    bloque[idx <= corte_val] = "validacion"
    bloque[idx <= corte_ent] = "entrenamiento"
    for nombre in ("entrenamiento", "validacion"):
        fechas = bloque.index[bloque == nombre]
        bloque[fechas[-purga:]] = "purga"
    return bloque


# ---------------------------------------------------------------------------
# Valores extremos y escalado (ajustados solo con entrenamiento)
# ---------------------------------------------------------------------------

class Preprocesador:
    """Recorte de extremos (winsorización) + estandarización de las entradas.

    Decisión sobre extremos en las ENTRADAS: los límites son los percentiles `p_inf` y
    `p_sup` de entrenamiento. Los valores fuera de ellos se llevan al límite, para que unos
    pocos días (abril de 2020, octubre de 2008) no dominen la media y la desviación del
    escalado ni saturen las activaciones de la red. El objetivo NO se recorta (ver
    `transformar_objetivo`).
    """

    def __init__(self, p_inf=0.005, p_sup=0.995, sin_recorte=("dias_sin_mercado",)):
        self.p_inf, self.p_sup = p_inf, p_sup
        self.sin_recorte = set(sin_recorte)

    def ajustar(self, X_entrenamiento):
        cols = [c for c in X_entrenamiento.columns if c not in self.sin_recorte]
        self.limites_ = pd.DataFrame({
            "inferior": X_entrenamiento[cols].quantile(self.p_inf),
            "superior": X_entrenamiento[cols].quantile(self.p_sup),
        })
        Xr = self.recortar(X_entrenamiento)
        self.media_ = Xr.mean()
        self.desv_ = Xr.std(ddof=0).replace(0, 1)
        return self

    def recortar(self, X):
        X = X.copy()
        for c, (inf, sup) in self.limites_.iterrows():
            X[c] = X[c].clip(inf, sup)
        return X

    def transformar(self, X):
        return (self.recortar(X) - self.media_) / self.desv_

    def conteo_recortes(self, X, bloque):
        """Cuántos valores se recortan por variable y por bloque."""
        filas = {}
        for nombre in ("entrenamiento", "validacion", "prueba"):
            Xb = X[bloque.reindex(X.index) == nombre]
            lim = self.limites_
            filas[nombre] = ((Xb[lim.index] < lim["inferior"]) | (Xb[lim.index] > lim["superior"])).sum()
        return pd.DataFrame(filas)

    def a_dict(self):
        return {
            "percentiles": [self.p_inf, self.p_sup],
            "limites": self.limites_.to_dict(orient="index"),
            "media": self.media_.to_dict(),
            "desviacion": self.desv_.to_dict(),
        }

    def guardar(self, ruta):
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(self.a_dict(), f, indent=2, ensure_ascii=False)


def transformar_objetivo(Y):
    """Objetivo en escala log(1 + vol).

    Decisión sobre extremos en el OBJETIVO: no se recortan ni se eliminan, porque son
    episodios reales (2008, COVID, abril de 2020, 2022) y son justo los que importan a la
    mesa de riesgo. La escala logarítmica reduce su peso en la pérdida sin borrarlos.
    """
    return np.log1p(Y)


# ---------------------------------------------------------------------------
# Ventanas de entrada
# ---------------------------------------------------------------------------

def crear_ventanas(X_escalado, Y, fechas, largo):
    """Ventanas deslizantes para los modelos secuenciales.

    Para cada fecha t de `fechas`, la entrada son las `largo` filas de X que terminan en t
    (incluida), en orden cronológico, y la salida es Y en t. La ventana puede empezar en un
    bloque anterior (solo usa información pasada), pero el objetivo siempre es del bloque.

    Devuelve X con forma (n, largo, n_variables), Y con forma (n, n_horizontes) y las fechas.
    """
    X_escalado = X_escalado.dropna()
    pos = pd.Series(np.arange(len(X_escalado)), index=X_escalado.index)
    validas = [d for d in fechas if d in pos.index and pos[d] >= largo - 1 and Y.loc[d].notna().all()]
    arr = X_escalado.to_numpy(dtype=np.float32)
    W = np.stack([arr[pos[d] - largo + 1: pos[d] + 1] for d in validas])
    return W, Y.loc[validas].to_numpy(dtype=np.float32), pd.DatetimeIndex(validas)
