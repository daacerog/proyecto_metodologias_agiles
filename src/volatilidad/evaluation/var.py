"""Backtest del VaR a 1 día construido con la volatilidad pronosticada.

El objetivo vol_1d es |retorno del día siguiente| anualizado, así que lo que pronostica cada
modelo es E|r|. Si el retorno es normal con desviación sigma, E|r| = sigma * sqrt(2 / pi), y
el VaR al nivel `nivel` es z * sigma, con z el cuantil normal.

Se cuenta una excepción cuando el retorno del día siguiente cae por debajo de -VaR, y se
aplican dos pruebas estándar de backtesting:

- Kupiec (1995), POF: ¿la proporción de excepciones coincide con 1 - nivel?
- Christoffersen (1998), independencia: ¿las excepciones llegan agrupadas?
"""

import numpy as np
import pandas as pd
from scipy import stats

DIAS_AÑO = 252


def var_desde_pronostico(vol_1d, nivel=0.95):
    """VaR a 1 día en % del precio, a partir de E|r| anualizado en %."""
    sigma = np.asarray(vol_1d, dtype=float) / np.sqrt(DIAS_AÑO) / np.sqrt(2 / np.pi)
    return stats.norm.ppf(nivel) * sigma


def _log_bernoulli(n_uno, n_cero, p):
    """Log-verosimilitud de n_uno éxitos y n_cero fracasos con probabilidad p."""
    resultado = 0.0
    if n_uno:
        resultado += n_uno * np.log(p)
    if n_cero:
        resultado += n_cero * np.log(1 - p)
    return resultado


def kupiec(excepciones, nivel):
    """Estadístico LR y p-valor de la prueba POF (chi2 con 1 grado de libertad)."""
    e = np.asarray(excepciones, dtype=int)
    n, x = len(e), int(e.sum())
    lr = -2 * (_log_bernoulli(x, n - x, 1 - nivel) - _log_bernoulli(x, n - x, x / n))
    return lr, float(stats.chi2.sf(lr, 1))


def christoffersen(excepciones):
    """Estadístico LR y p-valor de la prueba de independencia (chi2 con 1 g.l.)."""
    e = np.asarray(excepciones, dtype=int)
    previo, actual = e[:-1], e[1:]
    n = {(i, j): int(np.sum((previo == i) & (actual == j))) for i in (0, 1) for j in (0, 1)}
    p01 = n[0, 1] / max(n[0, 0] + n[0, 1], 1)
    p11 = n[1, 1] / max(n[1, 0] + n[1, 1], 1)
    p = (n[0, 1] + n[1, 1]) / len(actual)
    lr = -2 * (_log_bernoulli(n[0, 1] + n[1, 1], n[0, 0] + n[1, 0], p)
               - _log_bernoulli(n[0, 1], n[0, 0], p01)
               - _log_bernoulli(n[1, 1], n[1, 0], p11))
    return lr, float(stats.chi2.sf(lr, 1))


def backtest(retorno_siguiente, vol_1d, nivel=0.95):
    """Resumen del backtest de un modelo: excepciones, pruebas y VaR promedio."""
    var = var_desde_pronostico(vol_1d, nivel)
    exc = np.asarray(retorno_siguiente, dtype=float) < -var
    lr_k, p_k = kupiec(exc, nivel)
    lr_c, p_c = christoffersen(exc)
    return {
        "nivel": nivel,
        "dias": len(exc),
        "excepciones": int(exc.sum()),
        "esperadas": round(len(exc) * (1 - nivel), 1),
        "tasa_excepciones": float(exc.mean()),
        "kupiec_lr": lr_k,
        "kupiec_p": p_k,
        "christoffersen_lr": lr_c,
        "christoffersen_p": p_c,
        "var_promedio": float(np.mean(var)),
    }


def tabla_backtest(retorno_siguiente, pronosticos, niveles=(0.95, 0.99)):
    """Un renglón por modelo y nivel. `pronosticos`: {modelo: Serie vol_1d}, mismas fechas."""
    filas = [{"modelo": m, **backtest(retorno_siguiente, p, n)}
             for n in niveles for m, p in pronosticos.items()]
    return pd.DataFrame(filas)
