# Reporte de Datos

Este documento resume el análisis exploratorio de los datos del proyecto: pronóstico de la volatilidad realizada del petróleo WTI y Brent a 1, 5 y 22 días hábiles.

Las cifras salen de dos scripts, con fecha de corte 2026-11-23:

- [`scripts/preprocessing/main.py`](../../scripts/preprocessing/main.py), que hace la limpieza y la preparación.
- [`scripts/eda/main.py`](../../scripts/eda/main.py), que hace el análisis exploratorio. Las tablas quedan en [`tablas/`](tablas/) y las figuras en [`figuras/`](figuras/).

Las decisiones de limpieza y preparación están en la [definición de los datos](data_definition.md#preprocesamiento-y-preparación-para-el-modelado).

## Resumen general de los datos

El conjunto está formado por tres series de tiempo financieras públicas, guardadas como CSV con la fecha como índice:

| Fuente | Archivo | Filas | Variables | Período | Frecuencia | Tamaño |
|---|---|---|---|---|---|---|
| FRED | `fred_spot_*.csv` | 5.191 | 2 (spot de WTI y Brent) | 2007-01-01 a 2026-11-23 | diaria | 0,12 MB |
| Yahoo Finance | `yahoo_mercado_*.csv` | 5.011 | 16 (OHLC de futuros de WTI y Brent, OVX y VIX) | 2007-01-02 a 2026-11-23 | diaria | 1,46 MB |
| EIA | `eia_inventarios_*.csv` | 1.037 | 1 (inventarios de crudo) | 2007-01-05 a 2026-11-13 | semanal | 0,02 MB |

En total son 19 variables originales y 1,6 MB. Todas son numéricas continuas, los archivos se leen sin problemas de codificación (UTF-8) y los índices de fechas están ordenados y sin duplicados.

Del preprocesamiento sale un conjunto de modelado por crudo, desde el 2007-07-30. Tiene 9 variables de entrada, 3 variables objetivo y la asignación de cada fecha a un bloque:

| Bloque | Período | Filas WTI | Filas Brent |
|---|---|---|---|
| Entrenamiento | 2007-08 a 2018-11 | 2.831 | 2.831 |
| Validación | 2019-01 a 2021-11 | 689 | 735 |
| Prueba | 2022-01 a 2026-10 | 1.208 | 1.209 |

![Series en el tiempo](figuras/03_series_tiempo.png)

Las series muestran los episodios que definen el problema: el pico y la caída de 2008, el desplome de 2014 a 2016, el precio negativo del WTI en abril de 2020 y el salto de 2022. OVX, la volatilidad implícita del crudo, sube en los mismos momentos. Los inventarios tienen una dinámica más lenta.

## Resumen de calidad de los datos

| Serie | Nulos en crudo | % | Por festivo | Huecos de la fuente | Interpolados | Completados con respaldo | Nulos finales |
|---|---|---|---|---|---|---|---|
| `wti_spot` | 256 | 4,93 % | 184 | 62 | 20 | 34 | 193 |
| `brent_spot` | 165 | 3,18 % | 151 | 4 | 2 | 0 | 153 |
| `wti_fut_close` | 185 | 3,56 % | 5 | 0 | 0 | 0 | 7 |
| `brent_fut_close` | 381 | 7,34 % | 4 | 53 | 33 | 20 | 4 |
| `ovx_close` | 274 | 5,28 % | 5 | 0 | 0 | 0 | 5 |
| `vix_close` | 184 | 3,54 % | 3 | 0 | 0 | 0 | 3 |

![Nulos por año](figuras/02_nulos_por_año.png)

- **Nulos del inicio.** La mayor parte de los nulos de Brent futuro (153 en 2007) y de OVX (98) se deben a que esas series empiezan más tarde (2007-07-30 y 2007-05-10). Desaparecen al recortar los datos a la ventana común.
- **Festivos.** Los nulos restantes se explican sobre todo por festivos de EE. UU., NYSE o Reino Unido. No se rellenan, porque son días sin mercado y no datos perdidos.
- **Huecos de la fuente.** Hay dos concentraciones de días en que el otro instrumento del mismo crudo sí tiene precio: `wti_spot` en 2011 (48 nulos ese año) y `brent_fut_close` entre 2008 y 2014. Los huecos aislados se interpolan y las rachas se completan con el otro instrumento.
- **Valores imposibles.** WTI cerró en negativo el 20 de abril de 2020 (−37,63 USD en el futuro). El precio se anula, porque el logaritmo no está definido.
- **Inconsistencias OHLC.** En 69 días de Brent futuro el cierre queda fuera del rango [mínimo, máximo] del día. En 88 días la apertura, el máximo, el mínimo y el cierre son iguales, porque la fuente solo publicó el precio de liquidación. Se conserva el cierre y solo se corrige el rango diario.
- **Duplicados.** No hay.

![Nulos por origen](figuras/02_nulos_por_origen.png)

## Variable objetivo

La variable objetivo es la **volatilidad realizada futura**, en % anualizado, a 1, 5 y 22 días hábiles. Es continua y positiva, así que el problema es de **regresión**.

| Objetivo | Media | Mediana | Desv. | Mín. | Máx. | Asimetría | Curtosis (exceso) | Asimetría en log |
|---|---|---|---|---|---|---|---|---|
| WTI 1 día | 27,99 | 20,35 | 28,83 | 0,00 | 447,99 | 3,45 | 26,61 | −0,49 |
| WTI 5 días | 33,54 | 28,11 | 23,36 | 2,46 | 294,27 | 3,22 | 20,00 | 0,14 |
| WTI 22 días | 35,80 | 30,84 | 19,86 | 10,43 | 198,00 | 2,84 | 13,11 | 0,63 |
| Brent 1 día | 25,94 | 17,61 | 28,37 | 0,00 | 444,11 | 3,59 | 28,05 | −0,42 |
| Brent 5 días | 31,33 | 26,05 | 22,41 | 1,78 | 221,50 | 2,75 | 12,89 | 0,13 |
| Brent 22 días | 33,54 | 28,87 | 19,04 | 8,00 | 164,07 | 2,48 | 9,19 | 0,49 |

![Distribución del objetivo](figuras/04_distribucion_objetivo.png)

- **Asimetría.** Como el objetivo es continuo, no hay clases desbalanceadas. El equivalente es una distribución muy asimétrica (asimetría de 2,5 a 3,6) y con colas pesadas (curtosis en exceso de 9 a 28): la media supera a la mediana y los valores altos son mucho más frecuentes que en una normal.
- **Efecto del horizonte.** Ambas medidas bajan a medida que crece el horizonte, porque promediar más días suaviza la serie.
- **Escala logarítmica.** En escala `log(1 + vol)` la asimetría baja a valores entre −0,5 y 0,6. Por eso los modelos se entrenan en esa escala.

![Objetivo por bloque](figuras/04_objetivo_por_bloque.png)

| Volatilidad a 22 días | Media WTI | p95 WTI | Máx. WTI | Media Brent | p95 Brent | Máx. Brent |
|---|---|---|---|---|---|---|
| Entrenamiento | 33,77 | 75,21 | 125,33 | 30,69 | 65,95 | 101,25 |
| Validación | 38,69 | 62,29 | 198,00 | 39,14 | 128,94 | 164,07 |
| Prueba | 38,76 | 75,48 | 108,69 | 36,70 | 71,80 | 113,40 |

Cada bloque contiene al menos un episodio de estrés. Validación incluye el COVID, con un máximo por encima de cualquier valor de entrenamiento (198 contra 125 en WTI). Así que el modelo tendrá que extrapolar, y la evaluación no se hará solo en períodos tranquilos.

## Variables individuales

Las variables de entrada se construyen en el preprocesamiento y todas son conocidas al cierre del día t:

| Variable | Descripción | Media WTI | Desv. WTI | Observación |
|---|---|---|---|---|
| `ret` | Retorno logarítmico diario (%) | 0,00 | 2,50 | Centrado en cero, colas pesadas (mín. −28,2 %, máx. 16,4 %). |
| `ret_abs` | \|retorno\| anualizado | 27,90 | 28,19 | Medida diaria y ruidosa del tamaño del movimiento. |
| `vpas_5d`, `vpas_22d` | Volatilidad realizada pasada | 33,29 / 35,25 | 22,08 / 17,90 | Más suaves que `ret_abs`; muy asimétricas. |
| `rango` | ln(máx/mín) del día, anualizado | 54,08 | 34,15 | Recoge movimientos dentro del día que se revierten antes del cierre. |
| `log_ovx`, `log_vix` | Volatilidad implícita en logaritmo | 3,59 / 2,91 | 0,33 / 0,35 | El logaritmo reduce la cola derecha (OVX llegó a 325 en 2020). |
| `inv_cambio` | Cambio semanal de inventarios | 0,00 | 0,01 | Desplazado 6 días por el rezago de publicación de la EIA. |
| `dias_sin_mercado` | Días desde la observación anterior | 1,45 | 0,88 | 1 en días normales; hasta 5 con fines de semana largos. |

Antes de la estandarización, las entradas se recortan a los percentiles 0,5 y 99,5 de entrenamiento, que son unas 30 observaciones por variable. El objetivo no se recorta.

![Autocorrelación](figuras/05_autocorrelacion.png)

El hallazgo más importante sobre la dinámica es el **agrupamiento de volatilidad**:

- **Retornos sin memoria.** La autocorrelación de los retornos es casi nula (−0,03 en WTI con rezago 1), así que su dirección no se puede predecir.
- **Valor absoluto con memoria larga.** La del valor absoluto es positiva y significativa en los 60 rezagos: 0,24 con rezago 1, 0,15 con rezago 22 y 0,09 con rezago 60 en WTI. Brent da 0,27, 0,21 y 0,06.
- **Implicación.** Los días agitados tienden a seguir a días agitados. Por eso tiene sentido pronosticar la volatilidad a partir de una ventana de días pasados (60 días en las ventanas de entrada).

## Ranking de variables

Ranking por correlación de Spearman con el objetivo a 22 días, en el bloque de entrenamiento. Se usa Spearman porque se basa en el orden de los datos y no la distorsionan las colas pesadas.

| # | Variable | WTI 1 día | WTI 5 días | WTI 22 días | Brent 22 días |
|---|---|---|---|---|---|
| 1 | `log_ovx` | 0,38 | 0,65 | **0,79** | **0,79** |
| 2 | `vpas_22d` | 0,35 | 0,58 | 0,70 | 0,71 |
| 3 | `rango` | 0,31 | 0,52 | 0,63 | 0,56 |
| 4 | `vpas_5d` | 0,30 | 0,48 | 0,56 | 0,57 |
| 5 | `log_vix` | 0,23 | 0,39 | 0,47 | 0,44 |
| 6 | `ret_abs` | 0,17 | 0,29 | 0,34 | 0,32 |
| 7 | `inv_cambio` | 0,03 | 0,09 | 0,11 | 0,12 |
| 8 | `dias_sin_mercado` | 0,02 | 0,01 | 0,00 | 0,00 |
| 9 | `ret` | −0,05 | −0,07 | −0,07 | −0,06 |

- **Por horizonte.** Todas las correlaciones crecen con el horizonte. El objetivo a 1 día es un único retorno absoluto, muy ruidoso, y será el más difícil de pronosticar.
- **Variables débiles.** `ret`, `inv_cambio` y `dias_sin_mercado` tienen relación monótona casi nula con el objetivo. Aun así se conservan: `ret` permite a la red capturar el efecto apalancamiento (asimetría de la respuesta a caídas y subidas) y `dias_sin_mercado` representa los festivos. La selección definitiva se hará en el modelamiento.

## Relación entre variables explicativas y variable objetivo

![Spearman WTI](figuras/06_spearman_wti.png)

**Redundancia entre entradas.**

- **Pares más correlacionados.** `log_ovx` con `vpas_22d` (0,87): la volatilidad es persistente y OVX es una expectativa a 30 días. Le sigue `vpas_5d` con `vpas_22d` (0,74), en parte porque sus ventanas se traslapan.
- **Ninguno es casi idéntico.** OVX mira hacia adelante y la volatilidad pasada mira hacia atrás, así que se conservan ambas.
- **VIX.** Tiene una correlación moderada con OVX (0,63): aporta información del riesgo general del mercado que no es exclusiva del crudo.

![Correlación de precios](figuras/06_correlacion_precios.png)

**Precios en niveles frente a retornos.**

- **En niveles.** Todas las correlaciones están entre 0,97 y 1,00 por la tendencia común, y no distinguen entre series.
- **Entre instrumentos del mismo crudo.** En retornos, el spot y el futuro de WTI tienen 0,94 y son en buena parte redundantes. Se prefiere el futuro porque incluye máximo y mínimo. En Brent la correlación baja a 0,76.
- **Entre crudos.** Los futuros de WTI y Brent tienen 0,89: comparten información, pero no son la misma serie. Por eso se modelan por separado.

![Extremos por año](figuras/07_extremos_por_año.png)

**Valores extremos.** Con el criterio de z-score robusto mayor que 5, entre el 1 % y el 2,4 % de las observaciones son extremas. De ellas, entre el 68 % y el 83 % caen en episodios conocidos: la crisis de 2008 (51 de los 113 extremos de la volatilidad a 22 días de WTI), el COVID en 2020, la caída de 2014 a 2016 y la invasión de Ucrania en 2022. Como son eventos reales, se conservan en el objetivo.

## Conclusiones

1. **Calidad.** Los datos son de buena calidad: menos del 8 % de nulos por serie, todos con origen identificado (inicio tardío, festivos o huecos de la fuente) y tratados según ese origen. El único valor imposible es el precio negativo del WTI en abril de 2020.
2. **Objetivo.** Es una variable continua, muy asimétrica y con colas pesadas. Por eso se entrena en escala `log(1 + vol)` y se evalúa también con métricas en esa escala.
3. **Agrupamiento.** La memoria de la volatilidad, significativa hasta 60 días, justifica los modelos secuenciales con ventanas de entrada.
4. **Variables más informativas.** OVX y la volatilidad realizada pasada son las más útiles. Los inventarios y los días sin mercado aportan poco por sí solos.
5. **Extremos.** Los extremos corresponden a episodios reales y la validación supera los máximos de entrenamiento. Los modelos tendrán que extrapolar, y comparar contra GARCH y HAR-RV en esos episodios será clave para la mesa de riesgo.
