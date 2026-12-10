"""Modelos de referencia (línea base) para el pronóstico de volatilidad.

Son los modelos contra los que se comparan las redes:

- Persistencia: la volatilidad de los próximos días será igual a la de los últimos 22.
  Es la referencia más simple posible; cualquier modelo útil debe superarla.
- GARCH(1,1): el estándar de la industria. Modela la varianza condicional del retorno
  diario y la proyecta a varios días.
- HAR-RV (Corsi, 2009): regresión de la volatilidad futura sobre la volatilidad realizada
  diaria, semanal y mensual. Captura la memoria larga con un modelo lineal simple.
- HAR-RV-OVX: el HAR con la volatilidad implícita (OVX) como regresor adicional. La
  selección de características encontró que el OVX es la variable más informativa, así que
  es la referencia econométrica más exigente.

Todos se estiman solo con el bloque de entrenamiento y sus parámetros quedan fijos en
validación y prueba. Todos entregan la volatilidad pronosticada en % anualizado para
vol_1d, vol_5d y vol_22d.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model

OBJETIVOS = ["vol_1d", "vol_5d", "vol_22d"]
HORIZONTES = {"vol_1d": 1, "vol_5d": 5, "vol_22d": 22}
ANUAL_VAR = 252
# El objetivo a 1 día es |retorno|, no una desviación estándar. Si el retorno es normal con
# desviación sigma, su valor absoluto esperado es sigma * sqrt(2 / pi).
FACTOR_1D = np.sqrt(2 / np.pi)


# ---------------------------------------------------------------------------
# Persistencia
# ---------------------------------------------------------------------------

def persistencia(tabla):
    """Pronóstico ingenuo: la volatilidad realizada de los últimos 22 días, para todos los
    horizontes (con el factor de valor absoluto esperado a 1 día)."""
    v = tabla["vpas_22d"]
    return pd.DataFrame({"vol_1d": v * FACTOR_1D, "vol_5d": v, "vol_22d": v})


# ---------------------------------------------------------------------------
# GARCH(1,1)
# ---------------------------------------------------------------------------

class GARCH:
    """GARCH(1,1) con media constante y distribución normal, sobre retornos en %.

    `ajustar` estima omega, alpha y beta por máxima verosimilitud con los retornos de
    entrenamiento. `pronosticar` aplica esos parámetros fijos a toda la serie, de modo que
    en validación y prueba el modelo solo actualiza la varianza con los retornos nuevos.
    """

    def ajustar(self, retornos_entrenamiento):
        modelo = arch_model(retornos_entrenamiento, mean="Constant", vol="GARCH", p=1, q=1,
                            dist="normal")
        self.resultado_ = modelo.fit(disp="off")
        self.parametros_ = self.resultado_.params
        return self

    @property
    def persistencia(self):
        """alpha + beta: qué tan lento se desvanece un choque de volatilidad (cerca de 1 = lento)."""
        return float(self.parametros_["alpha[1]"] + self.parametros_["beta[1]"])

    @property
    def vida_media(self):
        """Días que tarda un choque en reducirse a la mitad."""
        return float(np.log(0.5) / np.log(self.persistencia))

    def pronosticar(self, retornos, desde):
        """Pronóstico hecho al cierre de cada fecha desde `desde`, con parámetros fijos.

        La varianza de cada uno de los próximos 22 días se convierte a los objetivos:
        a 5 y 22 días, raíz del promedio de las varianzas de esos días; a 1 día, la
        desviación del día siguiente por sqrt(2 / pi). Todo anualizado con 252.
        """
        fijo = arch_model(retornos, mean="Constant", vol="GARCH", p=1, q=1,
                          dist="normal").fix(self.parametros_)
        var = fijo.forecast(horizon=22, start=desde, reindex=False).variance
        return pd.DataFrame({
            "vol_1d": np.sqrt(ANUAL_VAR * var.iloc[:, 0]) * FACTOR_1D,
            "vol_5d": np.sqrt(ANUAL_VAR * var.iloc[:, :5].mean(axis=1)),
            "vol_22d": np.sqrt(ANUAL_VAR * var.iloc[:, :22].mean(axis=1)),
        })


# ---------------------------------------------------------------------------
# HAR-RV y HAR-RV-OVX
# ---------------------------------------------------------------------------

class HAR:
    """HAR en logaritmos, una regresión por horizonte:

        log(1 + vol_h) = b0 + bd log(1 + RV_d) + bw log(1 + RV_w) + bm log(1 + RV_m) [+ bo log(OVX)]

    con RV_d = |retorno| anualizado (`ret_abs`), RV_w = volatilidad de 5 días (`vpas_5d`) y
    RV_m = volatilidad de 22 días (`vpas_22d`). Se estima en logaritmos, igual que las
    redes, para que los picos extremos no dominen el ajuste. Los errores estándar son de
    Newey-West, porque los objetivos a 5 y 22 días se traslapan.

    Corrección del sesgo de retransformación: la regresión estima la media de log(1 + vol),
    y al devolverla con exp se obtiene algo cercano a la mediana, que queda por debajo de la
    media (el objetivo es asimétrico). Subestimar la volatilidad es el error más caro para
    la mesa de riesgo, así que el pronóstico se multiplica por el factor de "smearing" de
    Duan (1983): el promedio de exp(residuo) en entrenamiento.
    """

    COMPONENTES = {"RV_d": "ret_abs", "RV_w": "vpas_5d", "RV_m": "vpas_22d"}

    def __init__(self, con_ovx=False, corregir_sesgo=True):
        self.con_ovx = con_ovx
        self.corregir_sesgo = corregir_sesgo

    def regresores(self, tabla):
        X = pd.DataFrame({n: np.log1p(tabla[c]) for n, c in self.COMPONENTES.items()})
        if self.con_ovx:
            X["OVX"] = tabla["log_ovx"]
        return sm.add_constant(X)

    def ajustar(self, tabla_entrenamiento):
        X = self.regresores(tabla_entrenamiento)
        self.modelos_ = {}
        for h in OBJETIVOS:
            y = np.log1p(tabla_entrenamiento[h])
            self.modelos_[h] = sm.OLS(y, X).fit(cov_type="HAC",
                                                cov_kwds={"maxlags": HORIZONTES[h]})
        self.smearing_ = {h: float(np.mean(np.exp(m.resid))) if self.corregir_sesgo else 1.0
                          for h, m in self.modelos_.items()}
        return self

    def coeficientes(self):
        """Coeficientes, errores estándar de Newey-West y R² de cada horizonte."""
        filas = []
        for h, m in self.modelos_.items():
            for var in m.params.index:
                filas.append({"horizonte": h, "variable": var, "coeficiente": m.params[var],
                              "error_estandar": m.bse[var], "p_valor": m.pvalues[var]})
            filas.append({"horizonte": h, "variable": "R2", "coeficiente": m.rsquared})
            filas.append({"horizonte": h, "variable": "smearing",
                          "coeficiente": self.smearing_[h]})
        return pd.DataFrame(filas)

    def pronosticar(self, tabla):
        X = self.regresores(tabla)
        return pd.DataFrame({h: (1 + np.expm1(m.predict(X))) * self.smearing_[h] - 1
                             for h, m in self.modelos_.items()})
