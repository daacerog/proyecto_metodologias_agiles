"""Artefactos del despliegue: todo lo que la inferencia necesita, sin reentrenar.

Por activo se guarda una carpeta en despliegue/artefactos/<activo>/:

- har.json          Coeficientes y factor de smearing del HAR-RV-OVX (modelo principal).
- gru.json          Variables, escalado, largo de ventana y smearing de la GRU (opcional).
- GRU_semilla*.keras  Pesos de las redes que se promedian (opcional).

A diferencia de data/, esta carpeta sí se versiona, para que el servicio arranque desde un
clon limpio del repositorio. La GRU es opcional: sin sus archivos se despliega solo el HAR.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from volatilidad.models.econometricos import HAR, OBJETIVOS
from volatilidad.preprocessing.preparacion import Preprocesador

RAIZ = Path(__file__).resolve().parents[3]
DIR_ARTEFACTOS = RAIZ / "despliegue" / "artefactos"
ACTIVOS = {"wti": "wti_fut", "brent": "brent_fut"}


def escribir_json(ruta, contenido):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(contenido, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def leer_json(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# HAR-RV-OVX
# ---------------------------------------------------------------------------

def har_a_dict(har, entrenamiento):
    """Parámetros de un HAR ajustado, con el período de entrenamiento como referencia."""
    return {
        "modelo": "HAR-RV-OVX",
        "entrenamiento": [str(entrenamiento.index.min().date()),
                          str(entrenamiento.index.max().date())],
        "coeficientes": {h: {k: float(v) for k, v in m.params.items()}
                         for h, m in har.modelos_.items()},
        "smearing": har.smearing_,
    }


class HARDesplegado:
    """HAR-RV-OVX que pronostica con los coeficientes guardados (sin statsmodels.fit)."""

    def __init__(self, parametros):
        self.coeficientes = pd.DataFrame(parametros["coeficientes"])
        self.smearing = parametros["smearing"]

    def pronosticar(self, tabla):
        X = HAR(con_ovx=True).regresores(tabla)[self.coeficientes.index]
        return pd.DataFrame({h: np.exp(X @ self.coeficientes[h]) * self.smearing[h] - 1
                             for h in OBJETIVOS}).clip(lower=0)


# ---------------------------------------------------------------------------
# GRU
# ---------------------------------------------------------------------------

def preprocesador_desde_dict(d):
    """Inverso de `Preprocesador.a_dict`."""
    pre = Preprocesador(*d["percentiles"])
    pre.limites_ = pd.DataFrame.from_dict(d["limites"], orient="index")
    pre.media_ = pd.Series(d["media"])
    pre.desv_ = pd.Series(d["desviacion"])
    return pre


class GRUDesplegada:
    """Promedio de las redes GRU guardadas, con el escalado y el smearing de entrenamiento."""

    def __init__(self, carpeta):
        from volatilidad.models import redes as rd  # TensorFlow solo se carga si hay GRU

        carpeta = Path(carpeta)
        p = leer_json(carpeta / "gru.json")
        self.variables, self.largo = p["variables"], p["largo_ventana"]
        self.pre = preprocesador_desde_dict(p["preprocesador"])
        redes = [rd.keras.models.load_model(carpeta / a, compile=False) for a in p["pesos"]]
        self.conjunto = rd.Conjunto(redes, "X_sec")
        self.conjunto.smearing_ = np.array([p["smearing"][h] for h in OBJETIVOS])

    def pronosticar(self, tabla, n=1):
        """Pronóstico de las últimas `n` fechas con las variables completas."""
        X = self.pre.transformar(tabla[self.variables].dropna())
        n = min(n, len(X) - self.largo + 1)
        if n < 1:
            raise ValueError(f"La GRU necesita {self.largo} días de historia y hay {len(X)}")
        arr = X.to_numpy(dtype=np.float32)
        fin = range(len(X) - n + 1, len(X) + 1)
        return self.conjunto.pronosticar({
            "X_sec": np.stack([arr[i - self.largo: i] for i in fin]), "fechas": X.index[-n:]})


# ---------------------------------------------------------------------------

def cargar_modelos(activo, directorio=DIR_ARTEFACTOS):
    """{nombre: modelo} disponibles para el activo. El HAR es obligatorio."""
    carpeta = Path(directorio) / activo
    if not (carpeta / "har.json").exists():
        raise FileNotFoundError(
            f"No existe {carpeta / 'har.json'}. Ejecute: python scripts/deployment/exportar.py")
    modelos = {"HAR-RV-OVX": HARDesplegado(leer_json(carpeta / "har.json"))}
    if (carpeta / "gru.json").exists():
        modelos["GRU"] = GRUDesplegada(carpeta)
    return modelos
