"""Exporta los modelos elegidos en la fase 3 a despliegue/artefactos/.

- HAR-RV-OVX: se reestima con el bloque de entrenamiento (toma segundos) y se guardan sus
  coeficientes. Se comparan con los publicados en docs/modeling/tablas.
- GRU: se copian los pesos de data/modelos/<activo>/GRU_semilla*.keras, si existen, junto con
  el escalado. El smearing se recalcula y se compara con el publicado: si no coincide, los
  pesos no son los del reporte o los datos son otros, y no se exportan.

Requiere data/processed (scripts/preprocessing/main.py y scripts/features/main.py).

Uso, desde la raíz del repositorio:
    python scripts/deployment/exportar.py
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

from volatilidad.deployment import artefactos as art
from volatilidad.features import conjuntos as cj
from volatilidad.models import econometricos as eco

DIR_TABLAS = art.RAIZ / "docs" / "modeling" / "tablas"
LARGO_VENTANA = 60


def exportar_har(activo, tabla, destino):
    ent = tabla[tabla["bloque"] == "entrenamiento"]
    har = eco.HAR(con_ovx=True).ajustar(ent)
    art.escribir_json(destino / "har.json", art.har_a_dict(har, ent))

    publicado = pd.read_csv(DIR_TABLAS / f"baseline_{activo}_har-rv-ovx.csv")
    clave = ["horizonte", "variable"]
    par = har.coeficientes().merge(publicado, on=clave, suffixes=("", "_publicado"))
    dif = (par["coeficiente"] - par["coeficiente_publicado"]).abs().max()
    print(f"{activo}: HAR-RV-OVX exportado (diferencia máxima con el reporte: {dif:.4f})")


def exportar_gru(activo, tabla, dir_modelos, destino, tolerancia):
    """Exporta la GRU y devuelve True, o False si no hay pesos."""
    pesos = sorted((dir_modelos / activo).glob("GRU_semilla*.keras"))
    if not pesos:
        print(f"{activo}: sin pesos de GRU en {dir_modelos / activo}; se despliega solo el HAR")
        return False
    from volatilidad.models import redes as rd

    variables = cj.cargar_seleccion(activo)
    datos = cj.preparar(tabla, variables, LARGO_VENTANA)
    redes = [rd.keras.models.load_model(p, compile=False) for p in pesos]
    conjunto = rd.Conjunto(redes, "X_sec").ajustar_smearing(datos)

    publicado = (pd.read_csv(DIR_TABLAS / f"redes_{activo}_seleccion.csv")
                 .set_index("modelo").loc["GRU"])
    smearing = {h: float(s) for h, s in zip(eco.OBJETIVOS, conjunto.smearing_)}
    dif = max(abs(s / publicado[f"smearing_{h}"] - 1) for h, s in smearing.items())
    if dif > tolerancia:
        raise SystemExit(
            f"{activo}: el smearing de la GRU difiere {dif:.1%} del publicado (máximo "
            f"{tolerancia:.1%}). Los pesos o los datos no son los del reporte. No se exportó.")

    for p in pesos:
        shutil.copyfile(p, destino / p.name)
    art.escribir_json(destino / "gru.json", {
        "modelo": "GRU",
        "variables": variables,
        "largo_ventana": LARGO_VENTANA,
        "pesos": [p.name for p in pesos],
        "smearing": smearing,
        "preprocesador": datos["preprocesador"].a_dict(),
    })
    print(f"{activo}: GRU exportada con {len(pesos)} redes (smearing a {dif:.2%} del reporte)")
    return True


def main():
    parser = argparse.ArgumentParser(description="Exporta los modelos para el despliegue")
    parser.add_argument("--dir-modelos", type=Path, default=art.RAIZ / "data" / "modelos")
    parser.add_argument("--salida", type=Path, default=art.DIR_ARTEFACTOS)
    parser.add_argument("--tolerancia", type=float, default=0.02,
                        help="Diferencia relativa máxima del smearing de la GRU con el reporte")
    args = parser.parse_args()
    for activo in art.ACTIVOS:
        tabla = cj.cargar_caracteristicas(activo)
        destino = args.salida / activo
        exportar_har(activo, tabla, destino)
        exportar_gru(activo, tabla, args.dir_modelos, destino, args.tolerancia)
    print(f"Artefactos en {args.salida}")


if __name__ == "__main__":
    main()
