"""Pruebas del backtest del VaR con retornos sintéticos normales."""

import numpy as np

from volatilidad.evaluation import var

DIAS = 5000
SIGMA = 2.0  # % diario


def pronostico_correcto():
    """E|r| anualizado en %, el formato de vol_1d, para un sigma diario conocido."""
    return np.full(DIAS, SIGMA * np.sqrt(2 / np.pi) * np.sqrt(var.DIAS_AÑO))


def test_var_recupera_cuantil_normal():
    v = var.var_desde_pronostico(pronostico_correcto()[:1], nivel=0.95)
    assert np.isclose(v[0], 1.6449 * SIGMA, atol=1e-3)


def test_modelo_correcto_pasa_y_subestimado_falla():
    r = np.random.default_rng(0).normal(0, SIGMA, DIAS)
    bueno = var.backtest(r, pronostico_correcto(), 0.95)
    malo = var.backtest(r, pronostico_correcto() * 0.7, 0.95)
    assert abs(bueno["tasa_excepciones"] - 0.05) < 0.01 and bueno["kupiec_p"] > 0.05
    assert malo["kupiec_p"] < 0.01


def test_christoffersen_detecta_excepciones_agrupadas():
    exc = np.zeros(1000, dtype=int)
    exc[100:150] = 1
    assert var.christoffersen(exc)[1] < 0.01
