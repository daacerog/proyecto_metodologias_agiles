"""Entrenamiento de los modelos de Deep Learning: MLP, LSTM, GRU, TCN, Transformer y GARCH-LSTM.

Para cada activo y cada modelo:

1. Búsqueda aleatoria de hiperparámetros: se entrenan `--configuraciones` configuraciones
   con early stopping y se puntúan con el QLIKE de validación (promedio de los 3 horizontes).
2. Con la mejor configuración se entrenan `--semillas` redes con semillas distintas y se
   promedian sus pronósticos.
3. Se guardan los pronósticos de validación y prueba en data/predicciones/<activo>/<modelo>.csv
   y los pesos en data/modelos/<activo>/.

Las búsquedas quedan en docs/modeling/tablas/redes_<activo>_busqueda.csv y las
configuraciones elegidas en docs/modeling/tablas/redes_<activo>_seleccion.csv.

Requiere haber corrido antes scripts/features/main.py y scripts/training/baseline.py (el
híbrido usa el GARCH de los modelos de referencia).

Uso, desde la raíz del repositorio:
    python scripts/training/main.py                                  # todo (~1,5 h en CPU)
    python scripts/training/main.py --modelos GRU TCN --activos wti  # solo algunos
    python scripts/training/main.py --configuraciones 2 --semillas 1 # prueba rápida
Después, para comparar con los modelos de referencia:
    python scripts/evaluation/main.py --referencia HAR-RV-OVX
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from volatilidad.evaluation import metricas as mt
from volatilidad.evaluation import predicciones as pr
from volatilidad.features import conjuntos as cj
from volatilidad.models import econometricos as eco
from volatilidad.models import redes as rd

RAIZ = Path(__file__).resolve().parents[2]
VARIABLES_GARCH = ["log_garch_1d", "log_garch_22d"]


def titulo(texto):
    print(f"\n{'=' * 80}\n{texto}\n{'=' * 80}", flush=True)


def agregar_garch(tabla):
    """Agrega la volatilidad pronosticada por el GARCH(1,1) como variables de entrada.

    Los parámetros se estiman solo con entrenamiento y quedan fijos; el pronóstico de cada
    fecha usa los retornos hasta ese día. Se agregan el logaritmo de la volatilidad del día
    siguiente y el de la volatilidad promedio de los próximos 22 días.
    """
    ent = tabla[tabla["bloque"] == "entrenamiento"]
    garch = eco.GARCH().ajustar(ent["ret"])
    p = garch.pronosticar(tabla["ret"], desde=tabla.index[0])
    tabla = tabla.copy()
    tabla["log_garch_1d"] = np.log(p["vol_1d"] / eco.FACTOR_1D)
    tabla["log_garch_22d"] = np.log(p["vol_22d"])
    return tabla


def configurar_dispositivo():
    """Usa la GPU si TensorFlow la encuentra (no hace falta configurar nada más) y lo informa.

    La memoria de la GPU se reserva a medida que se necesita, en vez de ocuparla toda al
    arrancar, para no bloquear otros programas.
    """
    gpus = rd.tf.config.list_physical_devices("GPU")
    for g in gpus:
        rd.tf.config.experimental.set_memory_growth(g, True)
    if gpus:
        print(f"Entrenando en GPU: {[g.name for g in gpus]}", flush=True)
    else:
        print("No se encontró GPU: entrenando en CPU", flush=True)


def qlike_validacion(conjunto, datos):
    """QLIKE de validación promedio de los 3 horizontes (criterio de selección)."""
    v = datos["validacion"]
    pred = conjunto.pronosticar(v)
    return float(np.mean([mt.metrica(v["Y"][h], pred[h], "QLIKE") for h in mt.OBJETIVOS]))


def entrenar_modelo(nombre_activo, modelo, datos, args, dir_modelos):
    cfg = rd.MODELOS[modelo]
    configuraciones = rd.muestrear_configuraciones(cfg["espacio"], args.configuraciones,
                                                   semilla=args.semilla_busqueda)
    filas, mejor = [], None
    for i, hiper in enumerate(configuraciones, 1):
        t0 = time.time()
        red, epocas = rd.entrenar(cfg["construir"], hiper, datos, cfg["entrada"], semilla=0)
        c = rd.Conjunto([red], cfg["entrada"]).ajustar_smearing(datos)
        q = qlike_validacion(c, datos)
        filas.append({"modelo": modelo, **hiper, "epocas": epocas, "qlike_validacion": q,
                      "parametros": red.count_params()})
        print(f"  [{i}/{len(configuraciones)}] {hiper} -> QLIKE val {q:.4f}, "
              f"{epocas} épocas, {time.time() - t0:.0f} s", flush=True)
        if mejor is None or q < mejor[0]:
            mejor = (q, hiper, red, epocas)

    q, hiper, red0, epocas = mejor
    print(f"  Mejor: {hiper} (QLIKE val {q:.4f}). Entrenando {args.semillas} semillas...",
          flush=True)
    redes = [red0] + [rd.entrenar(cfg["construir"], hiper, datos, cfg["entrada"], semilla=s)[0]
                      for s in range(1, args.semillas)]
    conjunto = rd.Conjunto(redes, cfg["entrada"]).ajustar_smearing(datos)

    pr.guardar({b: conjunto.pronosticar(datos[b]) for b in ("validacion", "prueba")},
               nombre_activo, modelo)
    destino = dir_modelos / nombre_activo
    destino.mkdir(parents=True, exist_ok=True)
    for s, r in enumerate(redes):
        r.save(destino / f"{modelo}_semilla{s}.keras")

    seleccion = {"modelo": modelo, **{k: str(v) for k, v in hiper.items()},
                 "epocas_semilla0": epocas, "parametros": red0.count_params(),
                 "qlike_validacion_semilla0": q,
                 "qlike_validacion_conjunto": qlike_validacion(conjunto, datos),
                 **{f"smearing_{h}": f for h, f in zip(mt.OBJETIVOS, conjunto.smearing_)}}
    return pd.DataFrame(filas), seleccion


def main():
    parser = argparse.ArgumentParser(description="Entrenamiento de los modelos de Deep Learning")
    parser.add_argument("--activos", nargs="+", default=["wti", "brent"])
    parser.add_argument("--modelos", nargs="+", default=list(rd.MODELOS))
    parser.add_argument("--configuraciones", type=int, default=6,
                        help="Configuraciones de la búsqueda aleatoria por modelo")
    parser.add_argument("--semillas", type=int, default=3,
                        help="Redes que se promedian con la mejor configuración")
    parser.add_argument("--largo-ventana", type=int, default=60)
    parser.add_argument("--rezagos-mlp", type=int, default=5)
    parser.add_argument("--semilla-busqueda", type=int, default=42)
    args = parser.parse_args()
    configurar_dispositivo()

    dir_tablas = RAIZ / "docs" / "modeling" / "tablas"
    dir_modelos = RAIZ / "data" / "modelos"
    dir_tablas.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    for activo in args.activos:
        tabla = cj.cargar_caracteristicas(activo)
        variables = cj.cargar_seleccion(activo)
        datos = cj.preparar(tabla, variables, args.largo_ventana, args.rezagos_mlp)
        datos_garch = None
        busquedas, selecciones = [], []
        for modelo in args.modelos:
            titulo(f"{activo.upper()} - {modelo}")
            if modelo == "GARCH-LSTM":
                if datos_garch is None:
                    datos_garch = cj.preparar(agregar_garch(tabla), variables + VARIABLES_GARCH,
                                              args.largo_ventana, args.rezagos_mlp)
                d = datos_garch
            else:
                d = datos
            print(f"Variables: {d['variables']}")
            print("Muestras: " + ", ".join(f"{b} {len(d[b]['fechas'])}" for b in cj.BLOQUES))
            busqueda, seleccion = entrenar_modelo(activo, modelo, d, args, dir_modelos)
            busquedas.append(busqueda)
            selecciones.append(seleccion)

        sel = pd.DataFrame(selecciones).set_index("modelo")
        titulo(f"{activo.upper()} - Configuraciones seleccionadas")
        print(sel.round(4).to_string())
        # Si se entrenó solo una parte de los modelos, se actualizan sus filas
        for nombre, nuevo in (("busqueda", pd.concat(busquedas)), ("seleccion", sel.reset_index())):
            ruta = dir_tablas / f"redes_{activo}_{nombre}.csv"
            if ruta.exists():
                viejo = pd.read_csv(ruta)
                nuevo = pd.concat([viejo[~viejo["modelo"].isin(args.modelos)], nuevo])
            nuevo.to_csv(ruta, index=False)

    print(f"\nPronósticos en {pr.DIR_PREDICCIONES}. Siguiente paso:\n"
          "    python scripts/evaluation/main.py --referencia HAR-RV-OVX")


if __name__ == "__main__":
    main()
