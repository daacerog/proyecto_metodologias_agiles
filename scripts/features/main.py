"""Extracción y selección de características para WTI y Brent.

Lee los CSV crudos de data/raw, repite la limpieza de la fase 2, construye las 15
características candidatas y elige las que se usarán en el modelamiento.

Escribe en data/processed:
- caracteristicas_<activo>.csv   Candidatas, objetivos (vol_1d, vol_5d, vol_22d) y bloque.
- seleccion_<activo>.json        Variables seleccionadas y parámetros de la selección.

Y en docs/modeling (se versionan, porque los citan los reportes):
- tablas/caracteristicas_<activo>_*.csv   Puntajes de cada técnica, consenso, curva y redundancia.
- figuras/caracteristicas_<activo>.png    Importancia por técnica y curva de selección.

Uso, desde la raíz del repositorio:
    python scripts/features/main.py
    python scripts/features/main.py --min-votos 2
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from volatilidad.features import extraccion as ex
from volatilidad.features import seleccion as sel
from volatilidad.preprocessing import limpieza as lim

RAIZ = Path(__file__).resolve().parents[2]
FECHA_INICIO = "2007-01-01"
FECHA_FIN = "2026-11-23"
ACTIVOS = {"wti": "wti_fut", "brent": "brent_fut"}
CANDIDATAS = ex.VARIABLES_BASE + ex.VARIABLES_NUEVAS
NOMBRES_TECNICA = {"spearman": "Spearman |ρ|", "info_mutua": "Información mutua",
                   "lasso": "Lasso |coef|", "permutacion": "Permutación (ΔRMSE)"}


def titulo(texto):
    print(f"\n{'=' * 80}\n{texto}\n{'=' * 80}")


def graficar(nombre, res, ruta):
    """Importancia de cada técnica (normalizada, promedio de horizontes) y curva de selección."""
    orden = list(res["consenso"].index)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.2, 1]})

    norm = pd.DataFrame({
        NOMBRES_TECNICA[t]: (p.clip(lower=0) / p.clip(lower=0).max()).mean(axis=1)
        for t, p in res["puntajes"].items()
    }).loc[orden]
    im = ax1.imshow(norm.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax1.set_xticks(range(norm.shape[1]), norm.columns, rotation=20, ha="right")
    ax1.set_yticks(range(len(orden)),
                   [f"{v}  ✓" if v in res["seleccionadas"] else v for v in orden])
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            v = norm.iat[i, j]
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                     color="white" if v > 0.6 else "black")
    ax1.set_title("Importancia relativa por técnica\n(1 = la más importante; ✓ = seleccionada)")
    fig.colorbar(im, ax=ax1, fraction=0.04)

    curva = res["curva"]
    for h in ex.OBJETIVOS:
        ax2.plot(curva.index, curva[h] / curva[h].min(), marker="o", ms=3, label=h)
    sel_marcadas = [k for k in curva.index if curva.loc[k, "agregada"] in res["seleccionadas"]]
    ax2.plot(sel_marcadas, [0.997] * len(sel_marcadas), "v", color="tab:red",
             label="variable seleccionada")
    ax2.set_xticks(curva.index)
    ax2.set_xlabel("Número de variables (en orden del ranking de consenso)")
    ax2.set_ylabel("RMSE walk-forward / mejor RMSE del horizonte")
    ax2.set_title("Curva de verificación (Ridge, walk-forward 2013-2021, escala log)")
    ax2.legend()

    fig.suptitle(f"Selección de características - {nombre.upper()}", fontsize=14)
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


def procesar_activo(nombre, activo, limpio, args, dir_tablas, dir_figuras):
    tabla = ex.construir_caracteristicas(limpio, nombre, activo)
    salida = Path(args.salida)
    tabla.to_csv(salida / f"caracteristicas_{nombre}.csv", index_label="fecha")

    titulo(f"{nombre.upper()} - Características candidatas")
    print(f"{len(CANDIDATAS)} candidatas: {len(ex.VARIABLES_BASE)} de la fase 2 + "
          f"{len(ex.VARIABLES_NUEVAS)} nuevas {ex.VARIABLES_NUEVAS}")
    print(tabla["bloque"].value_counts(dropna=False).to_string())

    res = sel.seleccionar(tabla, CANDIDATAS, ex.OBJETIVOS, min_votos=args.min_votos)

    for tecnica, p in res["puntajes"].items():
        titulo(f"{nombre.upper()} - {NOMBRES_TECNICA[tecnica]}")
        print(p.sort_values("vol_22d", ascending=False).round(4).to_string())
        p.to_csv(dir_tablas / f"caracteristicas_{nombre}_{tecnica}.csv", index_label="variable")
    print("\nAlpha del Lasso por horizonte:", res["alphas_lasso"].round(5).to_dict())

    titulo(f"{nombre.upper()} - Pares redundantes (|ρ| > 0,9 en entrenamiento)")
    print(res["redundantes"].round(3).to_string(index=False))
    res["redundantes"].to_csv(dir_tablas / f"caracteristicas_{nombre}_redundantes.csv",
                              index=False)

    titulo(f"{nombre.upper()} - Ranking de consenso (puesto promedio, 1 = mejor) y votos")
    print(res["consenso"].round(2).to_string())
    res["consenso"].to_csv(dir_tablas / f"caracteristicas_{nombre}_consenso.csv",
                           index_label="variable")

    titulo(f"{nombre.upper()} - Curva de verificación (RMSE walk-forward, escala log)")
    print(res["curva"].round(4).to_string())
    res["curva"].to_csv(dir_tablas / f"caracteristicas_{nombre}_curva.csv")

    titulo(f"{nombre.upper()} - Comparación de conjuntos (RMSE walk-forward, escala log)")
    comp = res["comparacion"]
    print(comp.round(4).to_string())
    comp.to_csv(dir_tablas / f"caracteristicas_{nombre}_comparacion.csv", index_label="conjunto")
    print(f"\nVariables con al menos {args.min_votos} de 4 votos: {len(res['seleccionadas'])}")
    print("Seleccionadas:", res["seleccionadas"])
    print("Descartadas:  ", [v for v in CANDIDATAS if v not in res["seleccionadas"]])

    with open(salida / f"seleccion_{nombre}.json", "w", encoding="utf-8") as f:
        json.dump({
            "seleccionadas": res["seleccionadas"],
            "candidatas": CANDIDATAS,
            "min_votos": args.min_votos,
            "votos": res["consenso"]["votos"].astype(int).to_dict(),
        }, f, indent=2, ensure_ascii=False)

    graficar(nombre, res, dir_figuras / f"caracteristicas_{nombre}.png")
    return res


def main():
    parser = argparse.ArgumentParser(description="Extracción y selección de características")
    parser.add_argument("--fecha-inicio", default=FECHA_INICIO)
    parser.add_argument("--fecha-fin", default=FECHA_FIN)
    parser.add_argument("--entrada", default=str(RAIZ / "data" / "raw"))
    parser.add_argument("--salida", default=str(RAIZ / "data" / "processed"))
    parser.add_argument("--min-votos", type=int, default=3,
                        help="Votos (de 4 técnicas) que necesita una variable para seleccionarse")
    args = parser.parse_args()

    Path(args.salida).mkdir(parents=True, exist_ok=True)
    dir_tablas = RAIZ / "docs" / "modeling" / "tablas"
    dir_figuras = RAIZ / "docs" / "modeling" / "figuras"
    dir_tablas.mkdir(parents=True, exist_ok=True)
    dir_figuras.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 160)

    spot, mercado, inventarios = lim.leer_crudos(args.entrada, args.fecha_inicio, args.fecha_fin)
    limpio = lim.limpiar(spot, mercado, inventarios)

    resumen = {}
    for nombre, activo in ACTIVOS.items():
        resumen[nombre] = procesar_activo(nombre, activo, limpio, args, dir_tablas, dir_figuras)

    titulo("Resumen")
    for nombre, res in resumen.items():
        print(f"{nombre.upper():>6}: {len(res['seleccionadas'])} variables -> {res['seleccionadas']}")


if __name__ == "__main__":
    main()
