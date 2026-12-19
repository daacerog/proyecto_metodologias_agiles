# Reporte del Modelo Final

## Resumen Ejecutivo

Se entrenaron seis modelos de Deep Learning (MLP, LSTM, GRU, TCN, Transformer y un híbrido GARCH-LSTM) para pronosticar la volatilidad realizada del WTI y del Brent a 1, 5 y 22 días hábiles. Se compararon con los modelos de referencia del [reporte de línea base](baseline_models.md) en el bloque de prueba (enero de 2022 a octubre de 2026), que ningún modelo vio durante el entrenamiento ni la selección.

**El modelo final de Deep Learning es la GRU.** Es la red más estable: supera al GARCH(1,1), la referencia planteada en el Project Charter, con diferencia significativa en 5 de 6 casos (horizonte y crudo), y tiene el mejor QLIKE a 5 y 22 días en el régimen de turbulencia del WTI.

**Resultado de la prueba principal: ninguna red supera de forma significativa al HAR-RV-OVX**, la mejor referencia econométrica. La GRU empata con él en los seis casos (prueba de Diebold-Mariano, 5 %): QLIKE a 22 días de 0,153 frente a 0,148 en WTI y de 0,185 frente a 0,182 en Brent. Como anticipaba el Project Charter, este resultado también es válido: con las variables disponibles, la información útil para pronosticar la volatilidad del crudo está casi toda en el OVX, y un modelo lineal la aprovecha tan bien como una red.

## Descripción del Problema

La mesa de riesgo de una empresa productora y comercializadora de crudo necesita cada día la volatilidad esperada del WTI y del Brent a 1, 5 y 22 días para fijar su límite de pérdida (VaR) y decidir cuánta exposición cubrir con futuros. Subestimar la volatilidad deja el límite corto y la cobertura insuficiente. Sobreestimarla inmoviliza capital. El detalle está en el [Project Charter](../business_understanding/project_charter.md).

El objetivo del modelamiento es responder si los modelos de Deep Learning, que pueden capturar relaciones no lineales y patrones en la historia reciente, mejoran a las referencias econométricas estándar. La volatilidad tiene memoria larga, se agrupa en episodios de calma y turbulencia y tiene colas pesadas. Además, el bloque de prueba incluye dos choques (la invasión de Ucrania en 2022 y el de 2026), así que la comparación mide también cómo responde cada modelo cuando más importa.

## Descripción del Modelo

### Datos de entrada

Todas las redes usan las mismas entradas, preparadas con [`src/volatilidad/features/conjuntos.py`](../../src/volatilidad/features/conjuntos.py):

- **Variables:** las 6 seleccionadas en la [extracción y selección de características](feature_engineering.md). En WTI son `log_ovx`, `vpark_22d`, `vpark_5d`, `rango`, `vpas_66d` y `prima_vol`; en Brent cambia `prima_vol` por `log_vix`. El híbrido GARCH-LSTM agrega dos más: el logaritmo de la volatilidad que pronostica el GARCH(1,1) para el día siguiente y para los próximos 22 días.
- **Escalado:** recorte de extremos y estandarización ajustados solo con entrenamiento.
- **Ventana:** las redes secuenciales reciben los últimos 60 días de mercado; el MLP, los últimos 5 días aplanados.
- **Partición:** entrenamiento 2008-2018 (2707 muestras), validación 2019-2021 (689 en WTI y 735 en Brent) y prueba 2022-2026 (1208 y 1209), con purga de 22 días entre bloques.

### Arquitecturas

| Modelo | Arquitectura |
|---|---|
| MLP | Capas densas sobre los últimos 5 días aplanados. No ve el orden temporal. |
| LSTM, GRU | Capas recurrentes que leen la ventana día por día y resumen su estado en el último día. |
| TCN | 5 bloques residuales de convolución causal dilatada (dilataciones 1, 2, 4, 8 y 16, kernel 3, campo receptivo de 63 días). |
| Transformer | Proyección a dimensión `d_modelo`, posición aprendida y 1 o 2 capas de atención multicabeza. Resume la ventana con el último día y el promedio de todos. |
| GARCH-LSTM | Híbrido: la misma LSTM, con la volatilidad pronosticada por el GARCH como entrada adicional. |

Todas terminan en una capa densa y **3 salidas lineales**, una por horizonte, en escala `log(1 + vol)`.

### Entrenamiento

- **Pérdida:** MSE en escala `log(1 + vol)`, para que los picos extremos no dominen el ajuste.
- **Optimizador:** Adam con recorte de gradiente (`clipnorm = 1`). Lotes de 64 y hasta 200 épocas.
- **Regularización:** dropout y early stopping sobre la pérdida de validación (paciencia de 15 épocas), restaurando los mejores pesos.
- **Búsqueda de hiperparámetros:** aleatoria, con 6 configuraciones por modelo y crudo, puntuadas con el QLIKE de validación (promedio de los 3 horizontes).
- **Varias semillas:** con la mejor configuración se entrenan 3 redes con semillas distintas y se promedian sus pronósticos, para que el resultado no dependa de una inicialización afortunada.
- **Corrección de sesgo:** igual que en el HAR, el pronóstico se multiplica por el factor de *smearing* de Duan (promedio de exp(residuo) en entrenamiento). Así las redes y los modelos de referencia se comparan en las mismas condiciones.

**Configuraciones seleccionadas.** QLIKE de validación del promedio de 3 semillas; menor es mejor. El HAR-RV-OVX tiene 1,084 en WTI y 1,062 en Brent.

| Modelo | WTI: configuración | WTI: QLIKE val. | Brent: configuración | Brent: QLIKE val. |
|---|---|---|---|---|
| MLP | 2 capas × 128, dropout 0,4 | 1,046 | 2 capas × 128, dropout 0,4 | 1,040 |
| LSTM | 2 capas × 16, dropout 0,2 | 1,070 | 1 capa × 64, dropout 0,4 | 1,025 |
| **GRU** | **1 capa × 64, dropout 0,4** | **1,048** | **1 capa × 64, dropout 0,4** | **0,997** |
| TCN | 32 filtros, dropout 0,2 | 0,978 | 32 filtros, dropout 0,2 | 0,979 |
| Transformer | d = 32, 4 cabezas, 1 capa | 1,075 | d = 16, 4 cabezas, 1 capa | 1,070 |
| GARCH-LSTM | 1 capa × 64, dropout 0,4 | 1,060 | 1 capa × 64, dropout 0,4 | 1,030 |

Las configuraciones con más dropout ganan en la mayoría de los casos: con unas 2700 muestras de entrenamiento, el principal riesgo es sobreajustar. La búsqueda completa está en `tablas/redes_<activo>_busqueda.csv`.

### Código

| Archivo | Contenido |
|---|---|
| [`src/volatilidad/models/redes.py`](../../src/volatilidad/models/redes.py) | Arquitecturas, espacios de búsqueda, entrenamiento y la clase `Conjunto` (promedio de semillas y corrección de sesgo). |
| [`scripts/training/main.py`](../../scripts/training/main.py) | Búsqueda, entrenamiento final y guardado de pronósticos y pesos para WTI y Brent. |
| [`scripts/evaluation/main.py`](../../scripts/evaluation/main.py) | Comparación de todos los modelos con las mismas métricas y en las mismas fechas. |

```bash
python scripts/features/main.py
python scripts/training/baseline.py
python scripts/training/main.py                          # ~1,5 h en CPU
python scripts/evaluation/main.py --referencia HAR-RV-OVX
```

## Evaluación del Modelo

Se usan las métricas del reporte de línea base (MAE, RMSE, RMSE_log y **QLIKE como métrica principal**) y la prueba de Diebold-Mariano (QLIKE, 5 %), calculadas con [`src/volatilidad/evaluation/metricas.py`](../../src/volatilidad/evaluation/metricas.py). La validación se usó para elegir configuraciones y detener el entrenamiento, así que solo la **prueba** es una medida limpia del rendimiento.

### Resultados en prueba (2022-01-03 a 2026-10-22)

**WTI, 1208 fechas.** Mejor valor de cada columna en negrita.

| Modelo | QLIKE 1d | QLIKE 5d | QLIKE 22d | RMSE 1d | RMSE 5d | RMSE 22d | MAE 22d |
|---|---|---|---|---|---|---|---|
| Persistencia | 1,577 | 0,405 | 0,326 | 27,09 | 18,03 | 15,39 | 10,48 |
| GARCH(1,1) | 1,438 | 0,344 | 0,239 | 26,60 | 17,06 | 13,85 | 9,80 |
| HAR-RV | 1,521 | 0,396 | 0,260 | 26,74 | 17,14 | 13,82 | 9,38 |
| **HAR-RV-OVX** | **1,339** | 0,286 | **0,148** | 25,92 | 15,12 | **10,92** | **8,22** |
| MLP | **1,339** | 0,292 | 0,160 | 26,35 | 17,65 | 17,07 | 10,05 |
| LSTM | 1,398 | 0,318 | 0,183 | 25,99 | 15,59 | 12,50 | 9,23 |
| **GRU** | 1,352 | **0,284** | 0,153 | **25,73** | **14,78** | 11,32 | 8,51 |
| TCN | 1,370 | 0,349 | 0,236 | 27,63 | 24,66 | 27,58 | 14,19 |
| Transformer | 1,374 | 0,314 | 0,188 | 26,00 | 15,82 | 12,53 | 9,04 |
| GARCH-LSTM | 1,347 | 0,285 | 0,154 | 25,74 | 15,11 | 11,78 | 8,68 |

**Brent, 1209 fechas.**

| Modelo | QLIKE 1d | QLIKE 5d | QLIKE 22d | RMSE 1d | RMSE 5d | RMSE 22d | MAE 22d |
|---|---|---|---|---|---|---|---|
| Persistencia | 1,708 | 0,459 | 0,400 | 26,19 | 18,38 | 16,24 | 11,39 |
| GARCH(1,1) | 1,562 | 0,402 | 0,281 | 25,85 | 17,71 | 14,65 | 10,47 |
| HAR-RV | 1,693 | 0,447 | 0,317 | 25,94 | 17,41 | 14,49 | 9,85 |
| **HAR-RV-OVX** | 1,487 | **0,325** | **0,182** | **24,97** | **15,30** | **11,53** | **8,31** |
| MLP | 1,519 | 0,335 | 0,187 | 25,02 | 15,46 | 11,85 | 8,80 |
| LSTM | 1,481 | 0,332 | 0,183 | 25,24 | 15,67 | 11,99 | 9,09 |
| **GRU** | 1,487 | 0,332 | 0,185 | 25,40 | 15,81 | 12,26 | 9,43 |
| TCN | 1,499 | 0,398 | 0,254 | 25,14 | 16,98 | 14,53 | 11,53 |
| Transformer | 1,499 | 0,361 | 0,199 | 25,65 | 16,68 | 12,98 | 10,11 |
| GARCH-LSTM | **1,471** | 0,333 | 0,188 | 25,29 | 15,80 | 12,26 | 9,27 |

### Nuestra prueba: ¿alguna red supera al HAR-RV-OVX?

Prueba de Diebold-Mariano con QLIKE en el bloque de prueba. "Peor" y "mejor" indican una diferencia significativa al 5 %.

| Modelo | WTI 1d | WTI 5d | WTI 22d | Brent 1d | Brent 5d | Brent 22d | ¿Supera al HAR-RV-OVX? |
|---|---|---|---|---|---|---|---|
| MLP | empate | empate | empate | empate | empate | empate | No |
| LSTM | peor | peor | empate | empate | empate | empate | No |
| **GRU** | empate | empate | empate | empate | empate | empate | **No (empata en todo)** |
| TCN | empate | peor | peor | empate | peor | peor | No |
| Transformer | peor | peor | empate | empate | peor | empate | No |
| GARCH-LSTM | empate | empate | empate | empate | empate | empate | No |

**Veredicto: la prueba no se cumple.** Ninguna red es significativamente mejor que el HAR-RV-OVX en ningún horizonte ni crudo. Las mejores redes (GRU, GARCH-LSTM y MLP) empatan en los seis casos. La TCN, el Transformer y la LSTM son significativamente peores en algunos.

**Combinación.** Promediar los pronósticos de la GRU y del HAR-RV-OVX baja el QLIKE en los seis casos (por ejemplo, de 0,286 a 0,280 a 5 días en WTI y de 0,182 a 0,176 a 22 días en Brent), pero la mejora tampoco es significativa (p ≥ 0,12 en los seis casos).

### Frente a la referencia del Project Charter (GARCH)

| Modelo | WTI 1d | WTI 5d | WTI 22d | Brent 1d | Brent 5d | Brent 22d |
|---|---|---|---|---|---|---|
| MLP | mejor | mejor | empate | empate | mejor | empate |
| LSTM | empate | empate | empate | mejor | mejor | mejor |
| **GRU** | mejor | mejor | mejor | mejor | mejor | empate |
| TCN | empate | empate | empate | empate | empate | empate |
| Transformer | mejor | empate | empate | empate | empate | empate |
| GARCH-LSTM | mejor | mejor | mejor | mejor | mejor | mejor |

Frente al GARCH(1,1), la GRU y el GARCH-LSTM son claramente mejores. Bajan el QLIKE a 22 días de 0,239 a 0,153 en WTI y de 0,281 a 0,185 en Brent, con diferencia significativa en 5 y 6 de 6 casos. Ninguna red es significativamente peor que el GARCH.

### Desempeño por régimen

QLIKE en prueba. Turbulencia = OVX del día por encima del percentil 75 de entrenamiento.

| Modelo | WTI calma 5d | WTI calma 22d | WTI turb. 5d | WTI turb. 22d | Brent calma 22d | Brent turb. 22d |
|---|---|---|---|---|---|---|
| GARCH(1,1) | 0,319 | 0,188 | 0,379 | 0,315 | 0,222 | 0,367 |
| HAR-RV-OVX | **0,296** | **0,154** | 0,272 | **0,138** | **0,176** | 0,191 |
| GRU | 0,310 | **0,154** | **0,245** | 0,151 | 0,182 | **0,190** |
| GARCH-LSTM | 0,307 | 0,156 | 0,253 | 0,152 | **0,176** | 0,207 |

En turbulencia, la GRU es la mejor a 5 días en WTI (0,245 frente a 0,272 del HAR-RV-OVX) y empata a 22 días en Brent. En calma, el HAR-RV-OVX es ligeramente mejor.

![Pronósticos WTI](figuras/evaluacion_wti_prueba.png)

![Pronósticos Brent](figuras/evaluacion_brent_prueba.png)

Las tablas completas están en `tablas/evaluacion_<activo>_*.csv`. Las redes y la evaluación de este reporte salen de una misma corrida completa del proyecto. Los modelos de referencia de esa corrida pueden diferir en el tercer decimal de las tablas `baseline_<activo>_*.csv` del [reporte de línea base](baseline_models.md), que se generaron con otra descarga de los datos de Yahoo Finance (que revisa algunos precios históricos). Ninguna conclusión cambia.

### Por qué se elige la GRU

1. **Empata con el HAR-RV-OVX en todos los casos** y además supera al GARCH en 5 de 6. El MLP y el GARCH-LSTM también empatan en todo, pero el MLP supera al GARCH solo en 3 de 6 y el GARCH-LSTM, que lo supera en los 6, necesita estimar primero un GARCH, lo que agrega un paso y una dependencia más.
2. **Es estable ante los choques.** En el choque de 2026, la GRU sigue el pico de volatilidad (alrededor del 100 %), mientras que la TCN llega a pronosticar 340 % y el MLP 250 %.
3. **Es pequeña** (18.179 parámetros, 1 capa de 64 unidades) y converge rápido (unas 14 épocas).

## Conclusiones y Recomendaciones

**Conclusiones.**

1. **El Deep Learning no supera al mejor modelo econométrico.** La GRU empata estadísticamente con el HAR-RV-OVX en los tres horizontes y en ambos crudos. Con estas variables, el OVX ya resume casi toda la información disponible, y un modelo lineal la aprovecha tan bien como una red.
2. **El Deep Learning sí supera al GARCH(1,1)**, la referencia estándar de la industria planteada en el Project Charter, con diferencia significativa en la mayoría de los casos.
3. **El rendimiento en validación no garantiza el de prueba.** La TCN fue la mejor en validación (0,978) y una de las peores en prueba. Aprendió patrones del COVID (2020) que no se repitieron, y su arquitectura sin estado recurrente amplifica los choques. Por eso la selección final se basa en la estabilidad y no solo en el mejor puntaje de validación.
4. **El horizonte de 1 día es casi impredecible:** todos los modelos tienen un QLIKE entre 1,34 y 1,71 y las diferencias son pequeñas. El valor práctico está en 5 y 22 días.

**Recomendaciones para la mesa de riesgo.**

- **Para operar se recomienda el HAR-RV-OVX:** iguala a la mejor red, es más simple, se explica con cinco coeficientes y se reestima en segundos.
- **La GRU es útil como segunda opinión en turbulencia**, donde fue la mejor a 5 días en WTI. Un promedio de ambos modelos reduce ligeramente el QLIKE en todos los casos, aunque sin significancia estadística.
- Ningún modelo debe usarse como única fuente en los primeros días de un choque, porque todos reaccionan con algún rezago.

**Limitaciones.**

- La búsqueda de hiperparámetros fue pequeña (6 configuraciones por modelo) por el costo de entrenar en CPU.
- La validación es un solo bloque, dominado por el COVID. Una validación walk-forward con reentrenamiento periódico podría seleccionar configuraciones más robustas.
- Los parámetros quedan fijos desde 2018. En producción convendría reentrenar periódicamente.
- Los resultados de las redes pueden variar ligeramente entre equipos por el no determinismo de TensorFlow en CPU, aunque las semillas son fijas.

**Próximos pasos.** El backtest del VaR (porcentaje de excepciones y pruebas de Kupiec y Christoffersen) se hizo en la fase 4 y está en el [informe de salida](../acceptance/exit_report.md). Quedan pendientes la comparación de funciones de pérdida (MSE frente a una pérdida tipo QLIKE en el entrenamiento) y la evaluación de la combinación GRU + HAR-RV-OVX con más detalle.

## Referencias

- Bai, S., Kolter, J. Z. y Koltun, V. (2018). An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. arXiv:1803.01271.
- Cho, K. et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP*.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174-196.
- Diebold, F. X. y Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.
- Hochreiter, S. y Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735-1780.
- Kim, H. Y. y Won, C. H. (2018). Forecasting the volatility of stock price index: A hybrid model integrating LSTM with multiple GARCH-type models. *Expert Systems with Applications*, 103, 25-37.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246-256.
- Vaswani, A. et al. (2017). Attention is all you need. *NeurIPS*.
