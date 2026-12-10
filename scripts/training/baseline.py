"""Entrenamiento y comparación de los modelos de referencia (línea base).

Modelos: Persistencia, GARCH(1,1), HAR-RV y HAR-RV-OVX.

Lee data/processed/caracteristicas_<activo>.csv (lo deja scripts/features/main.py), estima
cada modelo con el bloque de entrenamiento y:

- Guarda sus pronósticos de validación y prueba en data/predicciones/<activo>/<modelo>.csv,
  para que scripts/evaluation/main.py los compare después con las redes.
- Compara los modelos entre sí, tomando la Persistencia como referencia básica, y guarda
  en docs/modeling/tablas/baseline_<activo>_*.csv los parámetros, las métricas, la prueba
  de Diebold-Mariano y el desempeño por régimen. La figura queda en
  docs/modeling/figuras/baseline_<activo>.png.

Uso, desde la raíz del repositorio:
    python scripts/training/baseline.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from volatilidad.evaluation import metricas as mt
from volatilidad.evaluation import predicciones as pr
from volatilidad.features import conjuntos as cj
from volatilidad.models import econometricos as eco

RAIZ = Path(__file__).resolve().parents[2]
ACTIVOS = ("wti", "brent")
BLOQUES = ("validacion", "prueba")
REFERENCIA = "Persistencia"


def titulo(texto):
    print(f"\n{'=' * 80}\n{texto}\n{'=' * 80}")


def por_bloque(pred, tabla):
    """Separa un pronóstico en validación y prueba según el bloque de cada fecha."""
    bloque = tabla["bloque"].reindex(pred.index)
    return {b: pred[bloque == b] for b in BLOQUES}


def aplanar(t):
    t = t.copy()
    t.columns = [f"{m}_{h}" for m, h in t.columns]
    return t


def entrenar(nombre, tabla, dir_tablas):
    """Estima los cuatro modelos y devuelve sus pronósticos {modelo: DataFrame}."""
    ent = tabla[tabla["bloque"] == "entrenamiento"]
    inicio_val = tabla.index[tabla["bloque"] == "validacion"][0]
    preds = {REFERENCIA: eco.persistencia(tabla)}

    titulo(f"{nombre.upper()} - GARCH(1,1)")
    garch = eco.GARCH().ajustar(ent["ret"])
    print(garch.parametros_.round(4).to_string())
    print(f"Persistencia alpha + beta = {garch.persistencia:.4f} "
          f"(vida media de un choque: {garch.vida_media:.0f} días)")
    pd.DataFrame({
        "parametro": list(garch.parametros_.index) + ["persistencia", "vida_media_dias"],
        "valor": list(garch.parametros_.values) + [garch.persistencia, garch.vida_media],
    }).to_csv(dir_tablas / f"baseline_{nombre}_garch.csv", index=False)
    preds["GARCH"] = garch.pronosticar(tabla["ret"], desde=inicio_val)

    for etiqueta, con_ovx in (("HAR-RV", False), ("HAR-RV-OVX", True)):
        titulo(f"{nombre.upper()} - {etiqueta} (coeficientes; errores de Newey-West)")
        har = eco.HAR(con_ovx=con_ovx).ajustar(ent)
        coef = har.coeficientes()
        print(coef.pivot(index="variable", columns="horizonte", values="coeficiente")
              [eco.OBJETIVOS].round(3).to_string())
        coef.to_csv(dir_tablas / f"baseline_{nombre}_{etiqueta.lower()}.csv", index=False)
        preds[etiqueta] = har.pronosticar(tabla)

    for modelo, p in preds.items():
        pr.guardar(por_bloque(p, tabla), nombre, modelo)
    return preds


def comparar(nombre, tabla, preds, dir_tablas, dir_figuras):
    y_real = tabla[mt.OBJETIVOS]
    for bloque in BLOQUES:
        fechas = tabla.index[tabla["bloque"] == bloque]
        pb = {m: p.reindex(fechas) for m, p in preds.items()}
        t = mt.tabla_metricas(y_real.loc[fechas], pb)
        titulo(f"{nombre.upper()} - Métricas en {bloque}")
        print(t.round(3).to_string())
        print(f"\nReducción del error frente a {REFERENCIA} (%; positivo = mejor):")
        print(mt.mejora_porcentual(t, REFERENCIA).drop(REFERENCIA).round(1).to_string())
        aplanar(t).to_csv(dir_tablas / f"baseline_{nombre}_metricas_{bloque}.csv",
                          index_label="modelo")

    fechas = tabla.index[tabla["bloque"] == "prueba"]
    pp = {m: p.reindex(fechas) for m, p in preds.items()}
    yp = y_real.loc[fechas]

    dm = pd.concat([
        mt.tabla_diebold_mariano(yp, pp, REFERENCIA, "QLIKE").assign(referencia=REFERENCIA),
        mt.tabla_diebold_mariano(yp, pp, "GARCH", "QLIKE").assign(referencia="GARCH"),
    ])
    titulo(f"{nombre.upper()} - Diebold-Mariano en prueba (QLIKE)")
    print(dm.round(4).to_string(index=False))
    dm.to_csv(dir_tablas / f"baseline_{nombre}_diebold_mariano.csv", index=False)

    reg = mt.regimen(tabla["log_ovx"], tabla.loc[tabla["bloque"] == "entrenamiento", "log_ovx"])
    por_reg = mt.tabla_por_regimen(yp, pp, reg)
    titulo(f"{nombre.upper()} - Desempeño por régimen en prueba")
    print(por_reg.round(3).to_string())
    aplanar(por_reg).to_csv(dir_tablas / f"baseline_{nombre}_regimen.csv")

    fig, ejes = plt.subplots(len(pp), 1, figsize=(14, 2.4 * len(pp)), sharex=True, sharey=True)
    for ax, (modelo, p) in zip(ejes, pp.items()):
        ax.plot(yp.index, yp["vol_22d"], color="lightgray", lw=1, label="realizada")
        ax.plot(p.index, p["vol_22d"], lw=1.2, label=modelo)
        ax.set_ylabel("% anual")
        ax.legend(loc="upper right")
    fig.suptitle(f"{nombre.upper()} - Volatilidad a 22 días realizada y pronosticada (prueba)")
    fig.tight_layout()
    fig.savefig(dir_figuras / f"baseline_{nombre}.png", dpi=110)
    plt.close(fig)


def main():
    dir_tablas = RAIZ / "docs" / "modeling" / "tablas"
    dir_figuras = RAIZ / "docs" / "modeling" / "figuras"
    dir_tablas.mkdir(parents=True, exist_ok=True)
    dir_figuras.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    for nombre in ACTIVOS:
        tabla = cj.cargar_caracteristicas(nombre)
        preds = entrenar(nombre, tabla, dir_tablas)
        comparar(nombre, tabla, preds, dir_tablas, dir_figuras)
    print(f"\nPronósticos guardados en {pr.DIR_PREDICCIONES}")


if __name__ == "__main__":
    main()
