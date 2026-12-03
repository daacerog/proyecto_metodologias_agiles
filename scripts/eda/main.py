"""Análisis exploratorio de datos (EDA) de la volatilidad del petróleo WTI y Brent.

Qué hace, en orden:
  1. Resumen general: filas, columnas, rango de fechas y tamaño de cada fuente.
  2. Calidad: nulos por columna antes y después de la limpieza, y nulos por año.
  3. Series en el tiempo: precios, volatilidad implícita (OVX, VIX) e inventarios.
  4. Variable objetivo: distribución de la volatilidad a 1, 5 y 22 días (asimetría, colas
     pesadas) en escala original y logarítmica, y su evolución por bloque de la partición.
  5. Hechos estilizados: autocorrelación de los retornos frente a la de su valor absoluto
     (agrupamiento de volatilidad), que justifica usar ventanas de días pasados.
  6. Relación entre variables: correlaciones de precios en niveles y en retornos, y
     correlación de Spearman de cada entrada con el objetivo.
  7. Valores extremos: cuántos hay por año y en qué episodios de mercado caen.

Entradas: los CSV de data/raw/ y data/processed/, que generan
    python scripts/data_acquisition/main.py
    python scripts/preprocessing/main.py

Salidas:
    docs/data/figuras/*.png   Gráficas para el reporte (data_summary.md).
    docs/data/tablas/*.csv    Tablas con las estadísticas del reporte.

Uso, desde la raíz del repositorio:
    python scripts/eda/main.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Guarda las figuras en archivo sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from volatilidad.preprocessing import limpieza as lim

RAIZ = Path(__file__).resolve().parents[2]
FECHA_INICIO = "2007-01-01"
FECHA_FIN = "2026-11-23"
ACTIVOS = ("wti", "brent")
HORIZONTES = ("1d", "5d", "22d")
COLORES_BLOQUE = {"entrenamiento": "tab:blue", "validacion": "tab:orange", "prueba": "tab:green"}

sns.set_theme(style="whitegrid", context="notebook")


def titulo(texto):
    print(f"\n{'=' * 80}\n{texto}\n{'=' * 80}")


def guardar_figura(fig, carpeta, nombre):
    ruta = carpeta / f"{nombre}.png"
    fig.savefig(ruta, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  figura: {ruta.relative_to(RAIZ)}")


def guardar_tabla(df, carpeta, nombre):
    ruta = carpeta / f"{nombre}.csv"
    df.to_csv(ruta)
    print(f"  tabla:  {ruta.relative_to(RAIZ)}")


def acf(x, rezagos):
    """Autocorrelación de una serie para los rezagos 1..rezagos."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)] - np.nanmean(x)
    var = np.dot(x, x)
    return np.array([np.dot(x[:-k], x[k:]) / var for k in range(1, rezagos + 1)])


# ---------------------------------------------------------------------------
# 1. Resumen general
# ---------------------------------------------------------------------------

def resumen_general(crudos, entrada, tablas):
    titulo("1. Resumen general de los datos")
    archivos = {"spot": "fred_spot", "mercado": "yahoo_mercado", "inventarios": "eia_inventarios"}
    filas = {}
    for nombre, df in crudos.items():
        ruta = Path(entrada) / f"{archivos[nombre]}_{FECHA_INICIO}_{FECHA_FIN}.csv"
        filas[nombre] = {
            "archivo": ruta.name,
            "filas": len(df),
            "columnas": df.shape[1],
            "inicio": df.index.min().date(),
            "fin": df.index.max().date(),
            "frecuencia_dias": int(df.index.to_series().diff().dt.days.mode()[0]),
            "disco_MB": round(ruta.stat().st_size / 1e6, 3),
            "nulos": int(df.isna().sum().sum()),
        }
    res = pd.DataFrame(filas).T
    print(res.to_string())
    guardar_tabla(res, tablas, "01_resumen_general")


# ---------------------------------------------------------------------------
# 2. Calidad
# ---------------------------------------------------------------------------

def calidad(crudos, limpio, figuras, tablas):
    titulo("2. Calidad de los datos: nulos antes y después de la limpieza")
    cols = ["wti_spot", "brent_spot", "wti_fut_close", "brent_fut_close", "ovx_close", "vix_close"]
    crudo = pd.concat([crudos["spot"], crudos["mercado"]], axis=1)[cols]
    res = limpio["resumen_nulos"].copy()
    res.insert(0, "nulos_crudo", crudo.isna().sum())
    res.insert(1, "pct_crudo", (100 * crudo.isna().mean()).round(2))
    print(res.to_string())
    guardar_tabla(res, tablas, "02_tratamiento_nulos")

    # Nulos por año en los datos crudos: muestra que se concentran al inicio y en 2011
    por_año = crudo.isna().groupby(crudo.index.year).sum()
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(por_año.T, cmap="Reds", annot=True, fmt="d", cbar=False, ax=ax,
                annot_kws={"size": 7})
    ax.set_title("Nulos por año en los datos crudos")
    ax.set_xlabel("")
    guardar_figura(fig, figuras, "02_nulos_por_año")

    # Origen de los nulos tras la limpieza
    origen = res[["festivos", "interpolados", "con_respaldo", "anulados"]]
    fig, ax = plt.subplots(figsize=(9, 4))
    origen.plot.barh(stacked=True, ax=ax, color=["#9e9e9e", "#4c72b0", "#dd8452", "#c44e52"])
    ax.set_title("Nulos por origen y tratamiento")
    ax.set_xlabel("días")
    guardar_figura(fig, figuras, "02_nulos_por_origen")


# ---------------------------------------------------------------------------
# 3. Series en el tiempo
# ---------------------------------------------------------------------------

def series_tiempo(limpio, figuras):
    titulo("3. Series en el tiempo")
    spot, mercado, inv = limpio["spot"], limpio["mercado"], limpio["inventarios"]
    fig, ejes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    mercado[["wti_fut_close", "brent_fut_close"]].plot(ax=ejes[0], lw=0.8)
    spot[["wti_spot", "brent_spot"]].plot(ax=ejes[0], lw=0.5, alpha=0.6, ls="--")
    ejes[0].set_title("Precios del crudo (USD por barril)")
    mercado[["ovx_close", "vix_close"]].plot(ax=ejes[1], lw=0.8)
    ejes[1].set_title("Volatilidad implícita (% anualizado)")
    (inv["inv_crudo"] / 1000).plot(ax=ejes[2], lw=0.8, color="tab:brown")
    ejes[2].set_title("Inventarios de crudo de EE. UU. (millones de barriles)")
    for ax in ejes:
        ax.set_xlabel("")
    guardar_figura(fig, figuras, "03_series_tiempo")


# ---------------------------------------------------------------------------
# 4. Variable objetivo
# ---------------------------------------------------------------------------

def objetivo(datasets, figuras, tablas):
    titulo("4. Variable objetivo: volatilidad realizada futura (% anualizado)")
    filas = {}
    for activo, d in datasets.items():
        for h in HORIZONTES:
            s = d[f"{activo}_vol_{h}"]
            filas[f"{activo}_vol_{h}"] = {
                **s.describe().round(2).to_dict(),
                "asimetria": round(s.skew(), 2),
                "curtosis_exceso": round(s.kurt(), 2),
                "asimetria_log": round(np.log1p(s).skew(), 2),
            }
    res = pd.DataFrame(filas).T
    print(res.to_string())
    guardar_tabla(res, tablas, "04_estadisticas_objetivo")

    # Distribución en escala original y logarítmica
    fig, ejes = plt.subplots(2, 3, figsize=(14, 7))
    d = datasets["wti"]
    for j, h in enumerate(HORIZONTES):
        s = d[f"wti_vol_{h}"]
        sns.histplot(s, bins=80, ax=ejes[0, j], color="tab:blue")
        ejes[0, j].set_title(f"WTI vol {h}: escala original")
        sns.histplot(np.log1p(s), bins=80, ax=ejes[1, j], color="tab:green")
        ejes[1, j].set_title(f"WTI vol {h}: log(1 + vol)")
    fig.suptitle("La escala logarítmica reduce la asimetría del objetivo")
    fig.tight_layout()
    guardar_figura(fig, figuras, "04_distribucion_objetivo")

    # Evolución por bloque de la partición temporal
    fig, ejes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for ax, (activo, d) in zip(ejes, datasets.items()):
        for b, c in COLORES_BLOQUE.items():
            s = d.loc[d["bloque"] == b, f"{activo}_vol_22d"]
            ax.plot(s.index, s, lw=0.8, color=c, label=b)
        ax.set_title(f"{activo.upper()}: volatilidad a 22 días por bloque")
        ax.set_ylabel("% anualizado")
        ax.legend(loc="upper left")
    guardar_figura(fig, figuras, "04_objetivo_por_bloque")

    # Comparación de bloques
    filas = {}
    for activo, d in datasets.items():
        for b in COLORES_BLOQUE:
            s = d.loc[d["bloque"] == b, f"{activo}_vol_22d"]
            filas[(activo, b)] = {"filas": len(s), "media": s.mean(), "mediana": s.median(),
                                  "p95": s.quantile(0.95), "max": s.max()}
    res = pd.DataFrame(filas).T.round(2)
    print("\nVolatilidad a 22 días por bloque:")
    print(res.to_string())
    guardar_tabla(res, tablas, "04_objetivo_por_bloque")


# ---------------------------------------------------------------------------
# 5. Hechos estilizados
# ---------------------------------------------------------------------------

def hechos_estilizados(datasets, figuras, tablas):
    titulo("5. Agrupamiento de volatilidad: autocorrelación de retornos y |retornos|")
    rezagos = 60
    banda = 1.96 / np.sqrt(len(datasets["wti"]))
    fig, ejes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    filas = {}
    for ax, (activo, d) in zip(ejes, datasets.items()):
        a_ret, a_abs = acf(d["ret"], rezagos), acf(d["ret"].abs(), rezagos)
        k = np.arange(1, rezagos + 1)
        ax.bar(k - 0.2, a_ret, width=0.4, label="retorno")
        ax.bar(k + 0.2, a_abs, width=0.4, label="|retorno|")
        ax.axhspan(-banda, banda, color="gray", alpha=0.2, label="banda 95 % (ruido)")
        ax.set_title(f"{activo.upper()}: autocorrelación")
        ax.set_xlabel("rezago (días de mercado)")
        ax.legend()
        filas[activo] = {
            "acf_ret_lag1": a_ret[0], "acf_abs_lag1": a_abs[0],
            "acf_abs_lag22": a_abs[21], "acf_abs_lag60": a_abs[59],
            "rezagos_abs_significativos": int((a_abs > banda).sum()),
        }
    guardar_figura(fig, figuras, "05_autocorrelacion")
    res = pd.DataFrame(filas).T.round(3)
    print(res.to_string())
    guardar_tabla(res, tablas, "05_autocorrelacion")


# ---------------------------------------------------------------------------
# 6. Relación entre variables
# ---------------------------------------------------------------------------

def relaciones(limpio, datasets, figuras, tablas):
    titulo("6. Relación entre variables")
    precios = pd.concat([limpio["spot"], limpio["mercado"][["wti_fut_close", "brent_fut_close"]]],
                        axis=1)
    precios = precios.where(precios > 0)
    retornos = np.log(precios).diff()
    fig, ejes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, tabla, nombre in [(ejes[0], precios, "Niveles"), (ejes[1], retornos, "Retornos logarítmicos")]:
        sns.heatmap(tabla.corr(), annot=True, fmt=".2f", vmin=0, vmax=1, cmap="Blues", ax=ax)
        ax.set_title(f"Correlación de precios: {nombre.lower()}")
    guardar_figura(fig, figuras, "06_correlacion_precios")
    guardar_tabla(retornos.corr().round(3), tablas, "06_correlacion_retornos")

    # Spearman: robusta a colas pesadas, mide relación monótona
    for activo, d in datasets.items():
        cols_y = [f"{activo}_vol_{h}" for h in HORIZONTES]
        cols_x = [c for c in d.columns if c not in cols_y + ["bloque"]]
        ent = d.loc[d["bloque"] == "entrenamiento"]
        corr = ent[cols_x + cols_y].corr(method="spearman")
        con_obj = corr.loc[cols_x, cols_y].sort_values(cols_y[-1], ascending=False)
        print(f"\n{activo.upper()}: Spearman de las entradas con el objetivo (entrenamiento)")
        print(con_obj.round(2).to_string())
        guardar_tabla(con_obj.round(3), tablas, f"06_spearman_objetivo_{activo}")

        fig, ejes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [3, 1.3]})
        sns.heatmap(corr.loc[cols_x, cols_x], annot=True, fmt=".2f", vmin=-1, vmax=1,
                    cmap="RdBu_r", ax=ejes[0])
        ejes[0].set_title("Entre entradas (redundancia)")
        sns.heatmap(con_obj, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="RdBu_r", ax=ejes[1])
        ejes[1].set_title("Entradas vs objetivo")
        fig.suptitle(f"{activo.upper()}: correlación de Spearman (bloque de entrenamiento)")
        guardar_figura(fig, figuras, f"06_spearman_{activo}")


# ---------------------------------------------------------------------------
# 7. Valores extremos
# ---------------------------------------------------------------------------

def extremos(procesado, figuras, tablas):
    titulo("7. Valores extremos por año y por episodio")
    fig, ejes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for ax, activo in zip(ejes, ACTIVOS):
        t = pd.read_csv(procesado / f"extremos_{activo}.csv", parse_dates=["fecha"])
        por_año = t.assign(año=t["fecha"].dt.year).pivot_table(
            index="año", columns="serie", values="valor", aggfunc="size", fill_value=0)
        por_año = por_año.reindex(range(2007, 2027), fill_value=0)
        por_año.plot.bar(ax=ax, width=0.8)
        ax.set_title(f"{activo.upper()}: valores extremos por año (z robusto > 5)")
        ax.set_ylabel("días")
        episodios = t.groupby(["episodio", "serie"]).size().unstack(fill_value=0)
        print(f"\n{activo.upper()}:")
        print(episodios.to_string())
        guardar_tabla(episodios, tablas, f"07_extremos_episodio_{activo}")
    ax.set_xlabel("")
    guardar_figura(fig, figuras, "07_extremos_por_año")


def main():
    parser = argparse.ArgumentParser(description="Análisis exploratorio de los datos")
    parser.add_argument("--entrada", default=str(RAIZ / "data" / "raw"))
    parser.add_argument("--procesado", default=str(RAIZ / "data" / "processed"))
    parser.add_argument("--salida", default=str(RAIZ / "docs" / "data"))
    args = parser.parse_args()

    procesado = Path(args.procesado)
    figuras = Path(args.salida) / "figuras"
    tablas = Path(args.salida) / "tablas"
    figuras.mkdir(parents=True, exist_ok=True)
    tablas.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 160)

    spot, mercado, inventarios = lim.leer_crudos(args.entrada, FECHA_INICIO, FECHA_FIN)
    crudos = {"spot": spot, "mercado": mercado, "inventarios": inventarios}
    limpio = lim.limpiar(spot, mercado, inventarios)

    datasets = {}
    for activo in ACTIVOS:
        ruta = procesado / f"dataset_{activo}.csv"
        if not ruta.exists():
            raise FileNotFoundError(f"No existe {ruta}. Ejecute primero: python scripts/preprocessing/main.py")
        datasets[activo] = pd.read_csv(ruta, index_col=0, parse_dates=True)

    resumen_general(crudos, args.entrada, tablas)
    calidad(crudos, limpio, figuras, tablas)
    series_tiempo(limpio, figuras)
    objetivo(datasets, figuras, tablas)
    hechos_estilizados(datasets, figuras, tablas)
    relaciones(limpio, datasets, figuras, tablas)
    extremos(procesado, figuras, tablas)
    print("\nEDA terminado.")


if __name__ == "__main__":
    main()
