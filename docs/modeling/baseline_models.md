# Reporte del Modelo Baseline

Este documento presenta los modelos de referencia (línea base) del proyecto y compara su rendimiento. Los modelos de Deep Learning se evalúan contra ellos en el [reporte del modelo final](model_report.md).

## Descripción del modelo

Se entrenan cuatro modelos de referencia de complejidad creciente. La **Persistencia** es la referencia básica: un modelo solo es útil si la supera.

| Modelo | Descripción | Parámetros |
|---|---|---|
| **Persistencia** | La volatilidad de los próximos días será igual a la de los últimos 22 días (`vpas_22d`). | Ninguno |
| **GARCH(1,1)** | Estándar de la industria. Modela la varianza condicional del retorno diario: σ²ₜ₊₁ = ω + α·r²ₜ + β·σ²ₜ, y la proyecta a 5 y 22 días. Distribución normal y media constante. | ω, α, β (máxima verosimilitud) |
| **HAR-RV** (Corsi, 2009) | Regresión de la volatilidad futura sobre la volatilidad realizada diaria, semanal y mensual. Captura la memoria larga con un modelo lineal. | 4 por horizonte (MCO) |
| **HAR-RV-OVX** | HAR-RV con la volatilidad implícita del crudo (OVX) como regresor adicional. Es la referencia más exigente, porque la [selección de características](feature_engineering.md) encontró que el OVX es la variable más informativa. | 5 por horizonte (MCO) |

**Estimación sin fuga de información.** Los parámetros se estiman **solo con entrenamiento** (2007-2018) y quedan fijos en validación (2019-2021) y prueba (2022-2026). El GARCH actualiza su varianza con los retornos nuevos, pero sin volver a estimar ω, α y β. Cada pronóstico usa solo información disponible al cierre del día en que se hace.

**Detalles de implementación.**

- **GARCH:** la varianza proyectada de cada uno de los próximos días se convierte al objetivo. A 5 y 22 días se usa la raíz del promedio de las varianzas, anualizada con 252. A 1 día el objetivo es el valor absoluto de un retorno, cuyo valor esperado con retornos normales es σ·√(2/π), así que se aplica ese factor (también a la Persistencia).
- **HAR:** se estima en logaritmos, `log(1 + vol_h) = b0 + bd·log(1 + RV_d) + bw·log(1 + RV_w) + bm·log(1 + RV_m) [+ bo·log(OVX)]`, para que los picos extremos no dominen el ajuste, igual que en las redes. Los errores estándar son de Newey-West, porque los objetivos a 5 y 22 días se traslapan.
- **Corrección de sesgo del HAR:** al devolver un pronóstico de escala logarítmica con la exponencial se obtiene algo cercano a la mediana, que queda por debajo de la media. Como subestimar la volatilidad es el error más caro para la mesa de riesgo, el pronóstico se multiplica por el factor de *smearing* de Duan (1983), el promedio de exp(residuo) en entrenamiento (1,42 a 1 día, 1,09 a 5 días y 1,03 a 22 días en WTI). Sin esta corrección, el HAR quedaba peor que la Persistencia en QLIKE a 1 día.

**Código.**

| Archivo | Contenido |
|---|---|
| [`src/volatilidad/models/econometricos.py`](../../src/volatilidad/models/econometricos.py) | `persistencia`, clase `GARCH` y clase `HAR` (con y sin OVX). |
| [`scripts/training/baseline.py`](../../scripts/training/baseline.py) | Entrena los cuatro modelos para WTI y Brent, guarda los pronósticos y genera las tablas y figuras de este reporte. |

```bash
python scripts/features/main.py     # si no existe data/processed/caracteristicas_<activo>.csv
python scripts/training/baseline.py
```

## Variables de entrada

| Modelo | Entradas |
|---|---|
| Persistencia | `vpas_22d`: volatilidad realizada de los últimos 22 días. |
| GARCH(1,1) | `ret`: serie de retornos logarítmicos diarios del futuro, en %. |
| HAR-RV | `ret_abs` (RV diaria), `vpas_5d` (RV semanal) y `vpas_22d` (RV mensual), en logaritmo. |
| HAR-RV-OVX | Las del HAR-RV más `log_ovx`. |

Los modelos de referencia usan sus entradas clásicas de la literatura, no las 6 variables seleccionadas para las redes, para que sirvan como punto de comparación estándar.

## Variable objetivo

Volatilidad realizada futura del futuro de WTI y de Brent, en % anualizado, a tres horizontes (ver [definición de los datos](../data/data_definition.md#2-objetivo)):

- `vol_1d`: valor absoluto del retorno del día siguiente.
- `vol_5d`, `vol_22d`: desviación estándar de los retornos de los 5 y 22 días siguientes.

## Evaluación del modelo

### Métricas de evaluación

Todas se calculan con [`src/volatilidad/evaluation/metricas.py`](../../src/volatilidad/evaluation/metricas.py), el mismo código con el que se evalúan las redes.

| Métrica | Qué mide | Por qué se usa |
|---|---|---|
| MAE | Error absoluto medio, en puntos de volatilidad anualizada. | Fácil de interpretar para la mesa de riesgo. |
| RMSE | Raíz del error cuadrático medio, en puntos. | Castiga más los errores grandes, que ocurren en los picos. |
| RMSE_log | RMSE en escala log(1 + vol). | Es la escala de entrenamiento de las redes y pesa menos los picos extremos. |
| QLIKE | σ²/σ̂² − ln(σ²/σ̂²) − 1 | Pérdida estándar para pronósticos de volatilidad (Patton, 2011). Es robusta al ruido del objetivo y castiga más subestimar que sobreestimar. **Es la métrica principal.** |

Además se aplica la **prueba de Diebold-Mariano** (con la corrección de Harvey, Leybourne y Newbold y varianza de Newey-West) para saber si las diferencias de QLIKE son estadísticamente significativas, y se analiza el desempeño por **régimen**: turbulencia si el OVX del día supera el percentil 75 de entrenamiento y calma en el resto.

### Resultados de evaluación

**Prueba (2022-01-03 a 2026-10-22), WTI, 1208 fechas.** Mejor valor de cada columna en negrita.

| Modelo | MAE 1d | MAE 5d | MAE 22d | RMSE 1d | RMSE 5d | RMSE 22d | QLIKE 1d | QLIKE 5d | QLIKE 22d |
|---|---|---|---|---|---|---|---|---|---|
| Persistencia | 19,01 | 12,99 | 10,48 | 27,09 | 18,03 | 15,39 | 1,577 | 0,405 | 0,326 |
| GARCH(1,1) | 18,81 | 12,43 | 9,80 | 26,60 | 17,06 | 13,85 | 1,438 | 0,344 | 0,239 |
| HAR-RV | 18,68 | 11,90 | 9,38 | 26,74 | 17,14 | 13,82 | 1,521 | 0,396 | 0,260 |
| HAR-RV-OVX | **18,58** | **10,98** | **8,22** | **25,92** | **15,12** | **10,92** | **1,339** | **0,286** | **0,148** |

**Prueba, Brent, 1209 fechas.**

| Modelo | MAE 1d | MAE 5d | MAE 22d | RMSE 1d | RMSE 5d | RMSE 22d | QLIKE 1d | QLIKE 5d | QLIKE 22d |
|---|---|---|---|---|---|---|---|---|---|
| Persistencia | 18,22 | 12,99 | 11,39 | 26,19 | 18,38 | 16,24 | 1,708 | 0,459 | 0,400 |
| GARCH(1,1) | 18,18 | 12,88 | 10,47 | 25,85 | 17,71 | 14,65 | 1,562 | 0,402 | 0,281 |
| HAR-RV | 17,73 | 11,95 | 9,85 | 25,94 | 17,41 | 14,49 | 1,693 | 0,447 | 0,317 |
| HAR-RV-OVX | **17,46** | **11,00** | **8,31** | **24,97** | **15,30** | **11,53** | **1,487** | **0,325** | **0,182** |

**Reducción del QLIKE frente a la Persistencia, en prueba (%; positivo = mejor):**

| Modelo | WTI 1d | WTI 5d | WTI 22d | Brent 1d | Brent 5d | Brent 22d |
|---|---|---|---|---|---|---|
| GARCH(1,1) | 8,8 | 15,2 | 26,6 | 8,5 | 12,4 | 29,8 |
| HAR-RV | 3,6 | 2,3 | 20,2 | 0,8 | 2,6 | 20,8 |
| HAR-RV-OVX | 15,1 | 29,3 | 54,8 | 12,9 | 29,1 | 54,6 |

**Prueba de Diebold-Mariano (QLIKE, prueba).** "Mejor" o "peor" indica una diferencia significativa al 5 %.

| Comparación | WTI 1d | WTI 5d | WTI 22d | Brent 1d | Brent 5d | Brent 22d |
|---|---|---|---|---|---|---|
| GARCH vs. Persistencia | mejor | mejor | mejor | mejor | mejor | mejor |
| HAR-RV vs. Persistencia | mejor | sin diferencia | mejor | sin diferencia | sin diferencia | mejor |
| HAR-RV-OVX vs. Persistencia | mejor | mejor | mejor | mejor | mejor | mejor |
| HAR-RV vs. GARCH | peor | peor | sin diferencia | peor | peor | sin diferencia |
| HAR-RV-OVX vs. GARCH | mejor | mejor | mejor | mejor | mejor | mejor |

**Desempeño por régimen (QLIKE a 22 días, prueba).**

| Modelo | WTI calma (716) | WTI turbulencia (492) | Brent calma (717) | Brent turbulencia (492) |
|---|---|---|---|---|
| Persistencia | 0,270 | 0,408 | 0,352 | 0,470 |
| GARCH(1,1) | 0,188 | 0,315 | 0,222 | 0,367 |
| HAR-RV | 0,197 | 0,352 | 0,246 | 0,421 |
| HAR-RV-OVX | **0,154** | **0,138** | **0,176** | **0,191** |

**Validación (2019-2021).** El orden de los modelos es el mismo: en QLIKE a 22 días, HAR-RV-OVX (0,691 en WTI, 0,588 en Brent) < HAR-RV (1,014 / 0,687) ≈ GARCH (0,953 / 0,697) < Persistencia (1,287 / 0,856). Los errores son más altos que en prueba porque la validación incluye el COVID y el precio negativo del WTI en 2020.

Las tablas completas, con todas las métricas, los dos bloques y los parámetros estimados, están en [`tablas/`](tablas/) (`baseline_<activo>_*.csv`).

![Pronósticos WTI](figuras/baseline_wti.png)

![Pronósticos Brent](figuras/baseline_brent.png)

### Parámetros estimados

| | WTI | Brent |
|---|---|---|
| GARCH: α | 0,069 | 0,052 |
| GARCH: β | 0,927 | 0,945 |
| GARCH: persistencia α + β | 0,995 | 0,998 |
| GARCH: vida media de un choque | 144 días | 272 días |
| HAR-RV a 22 días: bd / bw / bm | 0,015 / 0,050 / 0,683 | 0,014 / 0,045 / 0,692 |
| HAR-RV a 22 días: R² | 0,56 | 0,56 |
| HAR-RV-OVX a 22 días: coeficiente del OVX | 0,966 | 0,898 |
| HAR-RV-OVX a 22 días: R² | 0,68 | 0,68 |

## Análisis de los resultados

- **Todos los modelos superan a la Persistencia**, sobre todo a 22 días. El GARCH lo hace de forma significativa en los seis casos.
- **La ventaja crece con el horizonte.** A 1 día el objetivo es un solo retorno absoluto, muy ruidoso. Ningún modelo lo pronostica bien (QLIKE de 1,3 a 1,7) y las diferencias son pequeñas. A 22 días el objetivo es más suave y los modelos se separan.
- **El OVX es lo que más aporta.** Al agregarlo, el HAR pasa de empatar o perder con el GARCH a ser el mejor modelo en las 18 combinaciones de MAE, RMSE y QLIKE, horizonte y crudo en prueba. Además supera al GARCH de forma significativa en los tres horizontes y en ambos crudos. En el HAR-RV-OVX, el coeficiente del OVX es cercano a 1 y absorbe casi todo el peso de la volatilidad mensual (bm baja de 0,68 a 0,06 en WTI a 22 días). La expectativa del mercado de opciones ya incorpora la historia reciente.
- **En turbulencia, el HAR-RV-OVX casi no se degrada** (en WTI incluso mejora, y en Brent empeora 9 %). Los demás modelos empeoran entre 34 % y 79 % en QLIKE a 22 días al pasar de calma a turbulencia, porque solo miran hacia atrás y reaccionan tarde a los saltos. El OVX anticipa esos cambios, y es justo cuando más importa para el límite de pérdida.
- **HAR-RV frente a GARCH.** Sin el OVX, el HAR-RV es peor que el GARCH a 1 y 5 días y empata a 22 días. Con este conjunto de datos, la estructura de memoria larga del HAR no compensa la dinámica de la varianza condicional del GARCH.
- **Persistencia del GARCH.** α + β está muy cerca de 1 (0,995 y 0,998): los choques de volatilidad tardan meses en disiparse. Esto confirma la memoria larga encontrada en el EDA.

**Debilidades.**

- Todos los modelos reaccionan con rezago a los saltos de volatilidad. Se ve en el inicio de 2022 (invasión de Ucrania) y de 2026 en la figura, donde la línea pronosticada sube después de la realizada.
- El GARCH supone retornos normales. Las colas pesadas del petróleo hacen que subestime los días extremos.
- Los modelos HAR son lineales en logaritmos y no capturan interacciones entre variables ni cambios de régimen.

## Conclusiones

1. La referencia básica (Persistencia) es superada por todos los modelos estimados. El GARCH(1,1) lo hace con significancia estadística en todos los horizontes.
2. **La referencia que deben superar los modelos de Deep Learning es el HAR-RV-OVX.** Es el mejor modelo de referencia en MAE, RMSE y QLIKE en prueba, en los tres horizontes y en ambos crudos, y supera al GARCH de forma significativa. Para que las redes aporten valor no basta con superar al GARCH, que es la referencia que se planteó en el Project Charter.
3. El horizonte de 1 día es casi impredecible con estos modelos. Las conclusiones útiles para la mesa de riesgo están en 5 y 22 días.
4. **Posibles mejoras:** un GARCH con distribución t de Student o con asimetría (GJR-GARCH) para las colas pesadas y el efecto apalancamiento, y modelos no lineales que combinen el OVX con la historia de la volatilidad realizada. Esto último es lo que buscan los modelos de Deep Learning.

## Referencias

- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174-196.
- Diebold, F. X. y Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.
- Duan, N. (1983). Smearing estimate: a nonparametric retransformation method. *Journal of the American Statistical Association*, 78(383), 605-610.
- Harvey, D., Leybourne, S. y Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281-291.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246-256.
- Librería `arch` para Python: https://arch.readthedocs.io/
