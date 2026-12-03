"""Preprocesamiento: limpieza, objetivo, variables, extremos, partición, escalado y ventanas.

Lee los CSV crudos de data/raw (los deja scripts/data_acquisition/main.py) y escribe en
data/processed:

- datos_limpios.csv           Spot, mercado e inventarios limpios (ventana común).
- marcas_imputacion.csv       Qué fechas se interpolaron o completaron con respaldo.
- dataset_<activo>.csv        Variables, objetivo y bloque (entrenamiento/validación/prueba/purga).
- extremos_<activo>.csv       Días extremos detectados y su episodio de mercado.
- preprocesador_<activo>.json Límites de recorte y parámetros de escalado (de entrenamiento).
- ventanas_<activo>_L<largo>.npz  Arreglos listos para los modelos secuenciales.

Uso, desde la raíz del repositorio:
    python scripts/preprocessing/main.py
    python scripts/preprocessing/main.py --largo-ventana 60 --fecha-fin 2026-11-23
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from volatilidad.preprocessing import extremos as ext
from volatilidad.preprocessing import limpieza as lim
from volatilidad.preprocessing import preparacion as prep

RAIZ = Path(__file__).resolve().parents[2]
FECHA_INICIO = "2007-01-01"
FECHA_FIN = "2026-11-23"
ACTIVOS = {"wti": "wti_fut", "brent": "brent_fut"}


def titulo(texto):
    print(f"\n{'=' * 80}\n{texto}\n{'=' * 80}")


def preparar_activo(nombre, activo, limpio, largo, salida):
    mercado, inventarios = limpio["mercado"], limpio["inventarios"]
    anulados = limpio["no_positivos"].get(f"{activo}_close", [])

    retornos = prep.retornos_log(mercado[f"{activo}_close"], anulados)
    Y = prep.construir_objetivos(retornos, nombre)
    X = prep.construir_variables(mercado, inventarios, retornos, activo)

    base = X.join(Y).dropna()
    bloque = prep.particion_temporal(base.index)
    base["bloque"] = bloque

    titulo(f"{nombre.upper()} - Partición temporal")
    resumen = base.groupby("bloque").agg(
        filas=("ret", "size"),
        inicio=("ret", lambda s: s.index.min().date()),
        fin=("ret", lambda s: s.index.max().date()),
        **{f"vol_22d_{k}": (f"{nombre}_vol_22d", f) for k, f in
           [("media", "mean"), ("p95", lambda s: s.quantile(0.95)), ("max", "max")]},
    ).reindex(["entrenamiento", "purga", "validacion", "prueba"])
    print(resumen.round(2).to_string())

    # Extremos
    titulo(f"{nombre.upper()} - Valores extremos (z robusto > 5)")
    series = pd.DataFrame({"retorno": X["ret"], **{c: Y[c] for c in Y.columns}})
    tabla = ext.detectar_extremos(series)
    print(ext.resumen_extremos(tabla, series.count()).to_string())
    print("\nExtremos por episodio:")
    print(tabla.groupby(["episodio", "serie"]).size().unstack(fill_value=0).to_string())
    tabla.to_csv(salida / f"extremos_{nombre}.csv", index=False)

    cols_y = list(Y.columns)
    cols_x = list(X.columns)
    print("\nValores de validación/prueba por encima del máximo de entrenamiento (%):")
    print(ext.fuera_de_rango_entrenamiento(base[cols_y], bloque).to_string())

    # Recorte y escalado ajustados solo con entrenamiento
    pre = prep.Preprocesador().ajustar(base.loc[bloque == "entrenamiento", cols_x])
    titulo(f"{nombre.upper()} - Recorte de entradas (percentiles 0.5 y 99.5 de entrenamiento)")
    print(pre.limites_.round(3).to_string())
    print("\nValores recortados por bloque:")
    print(pre.conteo_recortes(base[cols_x], bloque).to_string())
    pre.guardar(salida / f"preprocesador_{nombre}.json")

    # Ventanas: las entradas se escalan sobre toda la serie de X (no solo las filas con
    # objetivo), para que las ventanas tengan los días previos aunque su objetivo sea nulo.
    Xs = pre.transformar(X.dropna())
    Y_log = prep.transformar_objetivo(Y)
    arreglos = {}
    titulo(f"{nombre.upper()} - Ventanas de entrada (largo = {largo} días de mercado)")
    for b in ("entrenamiento", "validacion", "prueba"):
        W, Yw, f = prep.crear_ventanas(Xs, Y_log, base.index[bloque == b], largo)
        arreglos.update({f"X_{b}": W, f"Y_{b}": Yw, f"fechas_{b}": f.strftime("%Y-%m-%d").to_numpy(dtype="U10")})
        print(f"{b:>13}: X {W.shape}, Y {Yw.shape}, {f.min().date()} a {f.max().date()}")
        if b == "entrenamiento":
            print(f"{'':>13}  media de X escalado = {W[:, -1, :].mean():.3f}, "
                  f"desviación = {W[:, -1, :].std():.3f}")
    np.savez_compressed(
        salida / f"ventanas_{nombre}_L{largo}.npz",
        **arreglos, variables=np.array(cols_x), objetivos=np.array(cols_y),
    )
    base.to_csv(salida / f"dataset_{nombre}.csv")


def main():
    parser = argparse.ArgumentParser(description="Preprocesamiento de los datos de volatilidad")
    parser.add_argument("--fecha-inicio", default=FECHA_INICIO)
    parser.add_argument("--fecha-fin", default=FECHA_FIN)
    parser.add_argument("--entrada", default=str(RAIZ / "data" / "raw"))
    parser.add_argument("--salida", default=str(RAIZ / "data" / "processed"))
    parser.add_argument("--largo-ventana", type=int, default=60)
    args = parser.parse_args()

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 160)

    spot, mercado, inventarios = lim.leer_crudos(args.entrada, args.fecha_inicio, args.fecha_fin)
    limpio = lim.limpiar(spot, mercado, inventarios)

    titulo("Limpieza")
    print("Ventana común desde:", limpio["inicio_comun"].date())
    for col, dias in limpio["no_positivos"].items():
        print(f"Precios <= 0 anulados en {col}: {[d.date().isoformat() for d in dias]}")
    print("\nTratamiento de nulos por origen:")
    print(limpio["resumen_nulos"].to_string())
    print("\nDías con apertura/cierre fuera del rango [mínimo, máximo]:")
    print(limpio["inconsistencias_ohlc"].to_string())

    pd.concat([limpio["spot"], limpio["mercado"]], axis=1).join(
        limpio["inventarios"], how="left"
    ).to_csv(salida / "datos_limpios.csv")
    limpio["marcas"].to_csv(salida / "marcas_imputacion.csv")

    for nombre, activo in ACTIVOS.items():
        preparar_activo(nombre, activo, limpio, args.largo_ventana, salida)

    print(f"\nArchivos guardados en {salida}")


if __name__ == "__main__":
    main()
