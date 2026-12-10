"""Evaluación comparativa de todos los modelos entrenados.

Lee los pronósticos que deja cada modelo en data/predicciones/<activo>/<modelo>.csv y los
compara con el mismo código, en las fechas que tienen todos en común:

- Métricas (MAE, RMSE, RMSE_log, QLIKE) por horizonte, en validación y en prueba.
- Mejora porcentual frente al modelo de referencia.
- Prueba de Diebold-Mariano de cada modelo frente a la referencia, en prueba.
- Métricas por régimen de mercado (calma / turbulencia según el OVX), en prueba.

Escribe en docs/modeling/tablas/evaluacion_<activo>_*.csv y docs/modeling/figuras/.

Uso, desde la raíz del repositorio (después de entrenar los modelos):
    python scripts/evaluation/main.py
    python scripts/evaluation/main.py --referencia HAR-RV --metrica-dm RMSE_log
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from volatilidad.evaluation import metricas as mt
from volatilidad.evaluation import predicciones as pr
from volatilidad.features import conjuntos as cj

RAIZ = Path(__file__).resolve().parents[2]
ACTIVOS = ("wti", "brent")
NOMBRE_BLOQUE = {"validacion": "Validación (2019-2021)", "prueba": "Prueba (2022 en adelante)"}


def titulo(texto):
    print(f"\n{'=' * 80}\n{texto}\n{'=' * 80}")


def aplanar(tabla):
    """Columnas (métrica, horizonte) -> 'métrica_horizonte', para guardar en CSV."""
    t = tabla.copy()
    t.columns = [f"{m}_{h}" for m, h in t.columns]
    return t


def graficar_prueba(nombre, y_real, preds, ruta, horizonte="vol_22d"):
    y_real, preds = mt.alinear(y_real, preds)
    fig, ejes = plt.subplots(len(preds), 1, figsize=(14, 2.3 * len(preds)), sharex=True,
                             sharey=True)
    ejes = [ejes] if len(preds) == 1 else ejes
    for ax, (modelo, p) in zip(ejes, preds.items()):
        ax.plot(y_real.index, y_real[horizonte], color="lightgray", lw=1, label="realizada")
        ax.plot(p.index, p[horizonte], lw=1.2, label=modelo)
        ax.legend(loc="upper right")
        ax.set_ylabel("% anual")
    fig.suptitle(f"{nombre.upper()} - Volatilidad a 22 días realizada y pronosticada (prueba)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


def evaluar_activo(nombre, args, dir_tablas, dir_figuras):
    tabla = cj.cargar_caracteristicas(nombre)
    y_real = tabla[mt.OBJETIVOS]
    modelos = list(pr.cargar(nombre, "prueba"))
    if not modelos:
        print(f"{nombre.upper()}: no hay pronósticos en data/predicciones/{nombre}/")
        return
    if args.referencia not in modelos:
        raise SystemExit(f"La referencia '{args.referencia}' no está entre {modelos}")
    orden = [args.referencia] + [m for m in modelos if m != args.referencia]

    for bloque in ("validacion", "prueba"):
        preds = pr.cargar(nombre, bloque)
        preds = {m: preds[m] for m in orden}
        yb, _ = mt.alinear(y_real, preds)
        titulo(f"{nombre.upper()} - {NOMBRE_BLOQUE[bloque]}: {len(yb)} fechas en común, "
               f"{yb.index.min().date()} a {yb.index.max().date()}")
        t = mt.tabla_metricas(y_real, preds)
        print(t.round(3).to_string())
        print(f"\nReducción del error frente a {args.referencia} (%; positivo = mejor):")
        print(mt.mejora_porcentual(t, args.referencia).drop(args.referencia).round(1).to_string())
        aplanar(t).to_csv(dir_tablas / f"evaluacion_{nombre}_metricas_{bloque}.csv",
                          index_label="modelo")

    prueba = pr.cargar(nombre, "prueba")
    preds = {m: prueba[m] for m in orden}

    titulo(f"{nombre.upper()} - Diebold-Mariano frente a {args.referencia} "
           f"({args.metrica_dm}, prueba)")
    dm = mt.tabla_diebold_mariano(y_real, preds, args.referencia, args.metrica_dm)
    print(dm.round(4).to_string(index=False))
    dm.to_csv(dir_tablas / f"evaluacion_{nombre}_diebold_mariano.csv", index=False)

    titulo(f"{nombre.upper()} - Desempeño por régimen (prueba)")
    ent = tabla.loc[tabla["bloque"] == "entrenamiento", "log_ovx"]
    reg = mt.regimen(tabla["log_ovx"], ent)
    por_reg = mt.tabla_por_regimen(y_real, preds, reg)
    print(por_reg.round(3).to_string())
    aplanar(por_reg).to_csv(dir_tablas / f"evaluacion_{nombre}_regimen.csv")

    graficar_prueba(nombre, y_real, preds, dir_figuras / f"evaluacion_{nombre}_prueba.png")


def main():
    parser = argparse.ArgumentParser(description="Evaluación comparativa de los modelos")
    parser.add_argument("--referencia", default="GARCH",
                        help="Modelo contra el que se comparan los demás")
    parser.add_argument("--metrica-dm", default="QLIKE", choices=["QLIKE", "RMSE_log", "RMSE"],
                        help="Pérdida usada en la prueba de Diebold-Mariano")
    args = parser.parse_args()
    args.metrica_dm = {"RMSE_log": "MSE_log", "RMSE": "MSE"}.get(args.metrica_dm,
                                                                  args.metrica_dm)

    dir_tablas = RAIZ / "docs" / "modeling" / "tablas"
    dir_figuras = RAIZ / "docs" / "modeling" / "figuras"
    dir_tablas.mkdir(parents=True, exist_ok=True)
    dir_figuras.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    for nombre in ACTIVOS:
        evaluar_activo(nombre, args, dir_tablas, dir_figuras)


if __name__ == "__main__":
    main()
