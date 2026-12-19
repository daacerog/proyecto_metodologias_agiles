"""Backtest del VaR a 1 día en el bloque de prueba (2022 en adelante).

Usa los modelos tal como quedaron desplegados (despliegue/artefactos: HAR-RV-OVX y GRU) y,
como referencia de la industria, los pronósticos del GARCH(1,1) en data/predicciones/.
Para cada modelo y nivel (95 % y 99 %) cuenta las excepciones y aplica las pruebas de
Kupiec y Christoffersen (ver volatilidad.evaluation.var).

Escribe docs/acceptance/tablas/backtest_var_<activo>.csv y
docs/acceptance/figuras/backtest_var_<activo>.png.

Uso, desde la raíz del repositorio (después de scripts/training/baseline.py):
    python scripts/evaluation/backtest_var.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from volatilidad.deployment import artefactos as art
from volatilidad.evaluation import predicciones as pr
from volatilidad.evaluation import var
from volatilidad.features import conjuntos as cj

RAIZ = Path(__file__).resolve().parents[2]
ACTIVOS = ("wti", "brent")
REFERENCIA = "GARCH"


def pronosticos_prueba(activo, tabla):
    """{modelo: Serie vol_1d} en las fechas de prueba que tienen todos los modelos."""
    salida = {}
    guardados = pr.cargar(activo, "prueba")
    if REFERENCIA in guardados:
        salida[REFERENCIA] = guardados[REFERENCIA]["vol_1d"]
    for nombre, modelo in art.cargar_modelos(activo).items():
        if nombre == "GRU":
            p = modelo.pronosticar(tabla, n=len(tabla))
        else:
            p = modelo.pronosticar(tabla)
        salida[nombre] = p["vol_1d"]
    fechas = tabla.index[tabla["bloque"] == "prueba"]
    fechas = fechas[tabla.loc[fechas, "ret"].shift(-1).notna()]
    for p in salida.values():
        fechas = fechas.intersection(p.dropna().index)
    return {m: p.loc[fechas] for m, p in salida.items()}, fechas


def graficar(activo, r_sig, pronosticos, ruta, modelo="HAR-RV-OVX", nivel=0.95):
    v = var.var_desde_pronostico(pronosticos[modelo], nivel)
    exc = r_sig < -v
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(r_sig.index, r_sig, color="lightgray", lw=0.8, label="retorno del día siguiente")
    ax.plot(r_sig.index, -v, color="tab:blue", lw=1, label=f"-VaR {nivel:.0%} ({modelo})")
    ax.scatter(r_sig.index[exc], r_sig[exc], color="tab:red", s=12,
               label=f"excepciones ({exc.sum()} de {len(exc)})")
    ax.set_ylabel("% diario")
    ax.set_ylim(max(r_sig.min(), -15), None)
    ax.legend(loc="lower left")
    ax.set_title(f"{activo.upper()} - Backtest del VaR a 1 día (prueba)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


def main():
    dir_tablas = RAIZ / "docs" / "acceptance" / "tablas"
    dir_figuras = RAIZ / "docs" / "acceptance" / "figuras"
    dir_tablas.mkdir(parents=True, exist_ok=True)
    dir_figuras.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    for activo in ACTIVOS:
        tabla = cj.cargar_caracteristicas(activo)
        pronosticos, fechas = pronosticos_prueba(activo, tabla)
        r_sig = tabla["ret"].shift(-1).loc[fechas]
        resultado = var.tabla_backtest(r_sig, pronosticos)
        print(f"\n{activo.upper()} - {len(fechas)} días, "
              f"{fechas.min().date()} a {fechas.max().date()}")
        print(resultado.round(3).to_string(index=False))
        resultado.to_csv(dir_tablas / f"backtest_var_{activo}.csv", index=False)
        graficar(activo, r_sig, pronosticos, dir_figuras / f"backtest_var_{activo}.png")


if __name__ == "__main__":
    main()
