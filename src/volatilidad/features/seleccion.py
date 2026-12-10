"""Selección de características con cuatro técnicas y un criterio de consenso.

Todo lo que se ajusta (escalado, Lasso, modelo de árboles) usa solo el bloque de
entrenamiento. El bloque de validación se usa para medir la importancia por permutación y
para elegir cuántas variables conservar. El bloque de prueba no se toca.

Técnicas:

1. Filtro, correlación de Spearman: relación monótona con el objetivo. No la distorsionan
   las colas pesadas.
2. Filtro, información mutua: capta también relaciones no monótonas.
3. Embebida, Lasso: regresión lineal con penalización L1 sobre las variables estandarizadas;
   las variables que no aportan quedan con coeficiente 0. La penalización se elige con
   validación cruzada temporal (TimeSeriesSplit) dentro de entrenamiento.
4. Envoltura, importancia por permutación: cuánto empeora en validación un modelo no lineal
   (gradient boosting) entrenado con todas las variables si se desordena una de ellas.

Decisión: cada técnica vota por las variables que considera relevantes y se seleccionan las
que reciben al menos 3 de 4 votos. Usar varias técnicas evita depender de los sesgos de una
sola: Spearman no ve relaciones no monótonas, la información mutua se infla con variables
que cambian poco (como los inventarios semanales), el Lasso reparte mal el peso entre
variables correlacionadas y la permutación subestima a las redundantes.

Verificación: las variables se ordenan por su puesto promedio en todas las técnicas
(consenso) y se mide el error walk-forward al agregarlas en ese orden (curva de selección),
para comprobar que descartar variables no empeora el pronóstico.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.model_selection import TimeSeriesSplit

from volatilidad.preprocessing.preparacion import Preprocesador

SEMILLA = 42


def bloques(tabla, variables, objetivos):
    """X escalado y objetivo en escala log(1 + vol) de entrenamiento y validación.

    El recorte y la estandarización se ajustan con entrenamiento (igual que en la fase 2).
    """
    cols = list(variables) + list(objetivos)
    ent = tabla[tabla["bloque"] == "entrenamiento"].dropna(subset=cols)
    val = tabla[tabla["bloque"] == "validacion"].dropna(subset=cols)
    pre = Preprocesador().ajustar(ent[variables])
    return {
        "X_ent": pre.transformar(ent[variables]), "Y_ent": np.log1p(ent[objetivos]),
        "X_val": pre.transformar(val[variables]), "Y_val": np.log1p(val[objetivos]),
    }


def _gbr():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=40, early_stopping=False,
                                         random_state=SEMILLA)


def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


# ---------------------------------------------------------------------------
# Las cuatro técnicas: cada una devuelve un DataFrame variables x horizontes
# ---------------------------------------------------------------------------

def spearman(d):
    """|rho| de Spearman entre cada variable y el objetivo, en entrenamiento."""
    X, Y = d["X_ent"], d["Y_ent"]
    return pd.DataFrame({h: X.corrwith(Y[h], method="spearman").abs() for h in Y.columns})


def informacion_mutua(d):
    """Información mutua (nats) entre cada variable y el objetivo, en entrenamiento."""
    X, Y = d["X_ent"], d["Y_ent"]
    return pd.DataFrame({
        h: mutual_info_regression(X, Y[h], n_neighbors=5, random_state=SEMILLA)
        for h in Y.columns
    }, index=X.columns)


def lasso(d, n_cortes=5):
    """|coeficiente| del Lasso con alpha elegido por validación cruzada temporal.

    Como las entradas están estandarizadas, los coeficientes son comparables entre sí.
    Devuelve también el alpha elegido en cada horizonte.
    """
    X, Y = d["X_ent"], d["Y_ent"]
    coefs, alphas = {}, {}
    for h in Y.columns:
        m = LassoCV(cv=TimeSeriesSplit(n_splits=n_cortes), random_state=SEMILLA,
                    max_iter=20000).fit(X, Y[h])
        coefs[h] = pd.Series(np.abs(m.coef_), index=X.columns)
        alphas[h] = m.alpha_
    return pd.DataFrame(coefs), pd.Series(alphas, name="alpha")


def permutacion(d, repeticiones=10):
    """Aumento del RMSE de validación al permutar cada variable (gradient boosting).

    El modelo se entrena con entrenamiento y la permutación se mide en validación, para
    premiar las variables que generalizan a un periodo que el modelo no vio.
    """
    X, Y = d["X_ent"], d["Y_ent"]
    imp = {}
    for h in Y.columns:
        m = _gbr().fit(X, Y[h])
        r = permutation_importance(m, d["X_val"], d["Y_val"][h], n_repeats=repeticiones,
                                   scoring="neg_root_mean_squared_error",
                                   random_state=SEMILLA, n_jobs=-1)
        imp[h] = pd.Series(r.importances_mean, index=X.columns)
    return pd.DataFrame(imp)


# ---------------------------------------------------------------------------
# Redundancia, consenso y curva de selección
# ---------------------------------------------------------------------------

def pares_redundantes(X, umbral=0.9):
    """Pares de variables con |rho| de Spearman mayor que `umbral` (en entrenamiento)."""
    c = X.corr(method="spearman")
    filas = [(a, b, c.loc[a, b]) for i, a in enumerate(c.index) for b in c.columns[i + 1:]
             if abs(c.loc[a, b]) > umbral]
    return pd.DataFrame(filas, columns=["variable_1", "variable_2", "spearman"])


def ranking_consenso(puntajes):
    """Promedio de los puestos de cada variable en todas las técnicas y horizontes.

    `puntajes`: {técnica: DataFrame variables x horizontes}, mayor = más importante.
    """
    puestos = pd.concat({t: p.rank(ascending=False) for t, p in puntajes.items()}, axis=1)
    resumen = pd.DataFrame({t: puestos[t].mean(axis=1) for t in puntajes})
    resumen["puesto_promedio"] = puestos.mean(axis=1)
    return resumen.sort_values("puesto_promedio")


def votos(puntajes, umbral_spearman=0.2, umbral_relativo=0.1):
    """Voto de cada técnica sobre cada variable (promedio de los tres horizontes).

    - Spearman: |rho| >= `umbral_spearman` (por debajo la relación se considera despreciable).
    - Información mutua y permutación: al menos `umbral_relativo` veces el puntaje de la
      variable más importante. Un umbral relativo evita que voten variables con puntajes
      positivos pero del tamaño del ruido.
    - Lasso: coeficiente distinto de 0 en al menos un horizonte.
    """
    def relevante(p):
        m = p.mean(axis=1)
        return m >= umbral_relativo * m.max()

    v = pd.DataFrame({
        "spearman": puntajes["spearman"].mean(axis=1) >= umbral_spearman,
        "info_mutua": relevante(puntajes["info_mutua"]),
        "lasso": (puntajes["lasso"] > 0).any(axis=1),
        "permutacion": relevante(puntajes["permutacion"]),
    })
    v["votos"] = v.sum(axis=1)
    return v


def error_walk_forward(tabla, cols, objetivos, años=range(2013, 2022), purga=22):
    """RMSE (escala log) de una regresión Ridge con las variables `cols`, por horizonte.

    Validación walk-forward sobre entrenamiento y validación (sin tocar prueba): para cada
    año de `años` se entrena con todo lo anterior, menos las últimas `purga` fechas, y se
    predice ese año. Así la verificación no depende solo del COVID (2020). Se usa un modelo
    lineal porque, a diferencia de los árboles, puede extrapolar a niveles de volatilidad
    que no vio, como hacen las redes.
    """
    cols = list(cols)
    t = tabla[tabla["bloque"].isin(["entrenamiento", "purga", "validacion"])]
    t = t.dropna(subset=cols + list(objetivos))
    err = {h: [] for h in objetivos}
    for a in años:
        ini, fin = pd.Timestamp(f"{a}-01-01"), pd.Timestamp(f"{a + 1}-01-01")
        ent = t[t.index < ini].iloc[:-purga]
        pru = t[(t.index >= ini) & (t.index < fin)]
        pre = Preprocesador().ajustar(ent[cols])
        Xe, Xp = pre.transformar(ent[cols]), pre.transformar(pru[cols])
        for h in objetivos:
            m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xe, np.log1p(ent[h]))
            err[h].append(_rmse(np.log1p(pru[h]), m.predict(Xp)))
    return pd.Series({h: float(np.mean(e)) for h, e in err.items()})


def curva_walk_forward(tabla, orden, objetivos):
    """Error walk-forward al usar las k primeras variables del ranking, para k = 1..n."""
    curva = pd.DataFrame({k: error_walk_forward(tabla, orden[:k], objetivos)
                          for k in range(1, len(orden) + 1)}).T
    curva.index.name = "k"
    curva.insert(0, "agregada", list(orden))
    return curva


def comparar_conjuntos(tabla, conjuntos, objetivos):
    """Error walk-forward de varios conjuntos de variables ({nombre: lista})."""
    return pd.DataFrame({n: error_walk_forward(tabla, c, objetivos)
                         for n, c in conjuntos.items()}).T


def seleccionar(tabla, variables, objetivos, min_votos=3):
    """Corre las cuatro técnicas, la votación, el consenso y la curva de verificación.

    Una variable se selecciona si al menos `min_votos` de las 4 técnicas la consideran
    relevante. Devuelve un diccionario con todas las tablas intermedias y la lista final,
    ordenada según el ranking de consenso.
    """
    d = bloques(tabla, variables, objetivos)
    coef_lasso, alphas = lasso(d)
    puntajes = {
        "spearman": spearman(d),
        "info_mutua": informacion_mutua(d),
        "lasso": coef_lasso,
        "permutacion": permutacion(d),
    }
    consenso = ranking_consenso(puntajes)
    v = votos(puntajes).loc[consenso.index]
    consenso = consenso.join(v.add_prefix("voto_").rename(columns={"voto_votos": "votos"}))
    seleccionadas = [c for c in consenso.index if consenso.loc[c, "votos"] >= min_votos]
    return {
        "puntajes": puntajes,
        "alphas_lasso": alphas,
        "redundantes": pares_redundantes(d["X_ent"]),
        "consenso": consenso,
        "curva": curva_walk_forward(tabla, list(consenso.index), objetivos),
        "comparacion": comparar_conjuntos(tabla, {
            "todas": variables,
            "seleccionadas": seleccionadas,
            "solo log_ovx": ["log_ovx"],
        }, objetivos),
        "seleccionadas": seleccionadas,
    }
