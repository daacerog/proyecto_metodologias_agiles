"""Identificación de valores extremos y su clasificación por episodio de mercado.

Criterio: z-score robusto, |x - mediana| / (1.4826 * MAD) > umbral. Se usa la mediana y la
desviación absoluta mediana (MAD) en lugar de la media y la desviación estándar porque los
retornos tienen colas pesadas y los propios extremos inflarían la desviación estándar.
"""

import pandas as pd

# Episodios conocidos de estrés en el mercado del crudo
EPISODIOS = [
    ("Crisis financiera 2008", "2008-09-01", "2009-06-30"),
    ("Primavera Árabe / Libia 2011", "2011-02-01", "2011-10-31"),
    ("Caída de precios 2014-2016", "2014-11-01", "2016-03-31"),
    ("COVID y WTI negativo 2020", "2020-02-15", "2020-12-31"),
    ("Invasión de Ucrania 2022", "2022-02-15", "2022-12-31"),
    ("Aranceles y Medio Oriente 2025", "2025-04-01", "2025-07-31"),
]


def z_robusto(x):
    mad = (x - x.median()).abs().median()
    return (x - x.median()) / (1.4826 * mad)


def detectar_extremos(series, umbral=5.0):
    """Tabla con los días extremos de cada serie (columna de un DataFrame)."""
    filas = []
    for col in series.columns:
        x = series[col].dropna()
        z = z_robusto(x)
        for fecha in z.index[z.abs() > umbral]:
            filas.append({"serie": col, "fecha": fecha, "valor": x[fecha], "z_robusto": z[fecha]})
    tabla = pd.DataFrame(filas)
    if tabla.empty:
        return tabla
    tabla["episodio"] = tabla["fecha"].map(episodio_de)
    return tabla.sort_values(["serie", "fecha"]).reset_index(drop=True)


def episodio_de(fecha):
    for nombre, ini, fin in EPISODIOS:
        if pd.Timestamp(ini) <= fecha <= pd.Timestamp(fin):
            return nombre
    return "Fuera de episodios conocidos"


def resumen_extremos(tabla, total_por_serie):
    """Cantidad y porcentaje de extremos por serie y cuántos caen en episodios conocidos."""
    g = tabla.groupby("serie")
    res = pd.DataFrame({
        "extremos": g.size(),
        "en_episodios": g["episodio"].apply(lambda e: (e != "Fuera de episodios conocidos").sum()),
    })
    res["pct_del_total"] = (100 * res["extremos"] / pd.Series(total_por_serie)).round(2)
    res["pct_en_episodios"] = (100 * res["en_episodios"] / res["extremos"]).round(1)
    return res


def fuera_de_rango_entrenamiento(Y, bloque):
    """Proporción de valores de validación y prueba por encima del máximo de entrenamiento.

    Indica cuántos casos tendría que extrapolar un modelo entrenado hasta 2018.
    """
    maximo = Y[bloque.reindex(Y.index) == "entrenamiento"].max()
    filas = {}
    for nombre in ("validacion", "prueba"):
        Yb = Y[bloque.reindex(Y.index) == nombre]
        filas[nombre] = (100 * (Yb > maximo).mean()).round(2)
    return pd.DataFrame(filas).assign(max_entrenamiento=maximo.round(1))


def extremos_por_año(tabla):
    if tabla.empty:
        return tabla
    return tabla.assign(año=tabla["fecha"].dt.year).pivot_table(
        index="año", columns="serie", values="valor", aggfunc="size", fill_value=0
    )

