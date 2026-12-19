# Informe de salida

## Resumen Ejecutivo

El proyecto pronostica la volatilidad realizada del WTI y del Brent a 1, 5 y 22 días hábiles para la mesa de riesgo de una empresa productora y comercializadora de crudo, que la usa para fijar su VaR y decidir su cobertura con futuros. Se compararon seis arquitecturas de Deep Learning con las referencias econométricas GARCH(1,1) y HAR-RV en el bloque de prueba (2022 a octubre de 2026), que no se usó para entrenar ni para elegir modelos.

- **El Deep Learning supera a la referencia de la industria (GARCH), pero no al mejor modelo econométrico.** La GRU, el modelo final de Deep Learning, mejora al GARCH con diferencia significativa en 5 de 6 casos y empata con el HAR-RV-OVX en los 6.
- **El VaR construido con los modelos desplegados pasa el backtest al 95 %** en ambos crudos (pruebas de Kupiec y Christoffersen).
- **Recomendación:** operar con el HAR-RV-OVX y usar la GRU como segunda opinión en turbulencia. Ambos quedaron desplegados en una API con Docker.

## Resultados del proyecto

**Entregables por etapa.**

| Etapa | Entregable |
|---|---|
| 1. Entendimiento del negocio y datos | [Project Charter](../business_understanding/project_charter.md); descarga por API de FRED, Yahoo Finance y EIA con copia en caché |
| 2. Preprocesamiento y EDA | Objetivo de volatilidad, partición cronológica con purga y escalado sin fuga ([datos](../data/data_summary.md)) |
| 3. Modelamiento | Selección de 6 de 15 características, 4 modelos de referencia y 6 redes con 3 semillas cada una ([modelo final](../modeling/model_report.md)) |
| 4. Despliegue y aceptación | API FastAPI en Docker con pruebas automáticas ([despliegue](../deployment/deploymentdoc.md)) y backtest del VaR (este informe) |

**Modelo final frente a la referencia.** QLIKE en prueba (menor es mejor):

| Crudo y horizonte | GARCH(1,1) | HAR-RV-OVX | GRU |
|---|---|---|---|
| WTI 5 días | 0,344 | 0,286 | 0,284 |
| WTI 22 días | 0,239 | 0,148 | 0,153 |
| Brent 5 días | 0,402 | 0,325 | 0,332 |
| Brent 22 días | 0,281 | 0,182 | 0,185 |

A 22 días, el HAR-RV-OVX y la GRU reducen el error del GARCH entre un 34 % y un 38 %. La diferencia entre ambos no es significativa (Diebold-Mariano al 5 %).

### Backtest del VaR (prueba de aceptación)

Es la prueba que el Project Charter fijó para la entrega final: ¿cómo le habría ido a la mesa usando estos pronósticos sobre el histórico? Con la volatilidad a 1 día de cada modelo se calcula el VaR diario bajo normalidad y se cuenta cuántas veces el retorno del día siguiente cae por debajo de él (excepciones). Se usan los modelos tal como están desplegados. Código: [`scripts/evaluation/backtest_var.py`](../../scripts/evaluation/backtest_var.py) y [`src/volatilidad/evaluation/var.py`](../../src/volatilidad/evaluation/var.py).

- **Kupiec:** ¿la proporción de excepciones es la esperada (5 % o 1 %)?
- **Christoffersen:** ¿las excepciones llegan agrupadas, en rachas?

En ambas pruebas, un p-valor mayor que 0,05 significa que el modelo pasa.

**Prueba, del 3 de enero de 2022 al 21 de octubre de 2026 (1.207 días en WTI y 1.208 en Brent).** Excepciones observadas frente a las esperadas y p-valor de cada prueba:

| Crudo | Nivel | Modelo | Excepciones (esperadas) | Kupiec p | Christoffersen p | VaR promedio |
|---|---|---|---|---|---|---|
| WTI | 95 % | GARCH | 64 (60) | 0,63 | 0,39 | 4,05 % |
| WTI | 95 % | **HAR-RV-OVX** | **58 (60)** | **0,76** | 0,21 | 4,08 % |
| WTI | 95 % | GRU | 69 (60) | 0,26 | 0,59 | 3,98 % |
| WTI | 99 % | GARCH | 21 (12) | **0,02** | 0,05 | 5,73 % |
| WTI | 99 % | HAR-RV-OVX | 17 (12) | 0,18 | 0,24 | 5,77 % |
| WTI | 99 % | GRU | 19 (12) | 0,06 | 0,30 | 5,63 % |
| Brent | 95 % | GARCH | 64 (60) | 0,64 | 0,39 | 3,86 % |
| Brent | 95 % | HAR-RV-OVX | 71 (60) | 0,17 | 0,18 | 3,64 % |
| Brent | 95 % | GRU | 71 (60) | 0,17 | 0,18 | 3,71 % |
| Brent | 99 % | GARCH | 28 (12) | **0,00** | 0,68 | 5,45 % |
| Brent | 99 % | HAR-RV-OVX | 25 (12) | **0,00** | 0,54 | 5,15 % |
| Brent | 99 % | GRU | 23 (12) | **0,01** | 0,46 | 5,25 % |

En negrita, los rechazos (p < 0,05). Las tablas completas están en [`tablas/`](tablas/).

![Backtest del VaR, WTI](figuras/backtest_var_wti.png)

![Backtest del VaR, Brent](figuras/backtest_var_brent.png)

**Interpretación.**

1. **Al 95 %, el nivel que usa la mesa, los tres modelos pasan las dos pruebas en ambos crudos.** El HAR-RV-OVX del WTI es el más preciso: 58 excepciones frente a 60 esperadas.
2. **Las excepciones no se agrupan** (Christoffersen nunca rechaza). El VaR se ajusta a tiempo cuando cambia el régimen, como se ve en el choque de 2026 en la figura, en vez de acumular pérdidas seguidas.
3. **Al 99 % sobran excepciones**, sobre todo en Brent, donde los tres modelos fallan. El problema no es el pronóstico de volatilidad sino el supuesto de normalidad: el crudo tiene colas pesadas, como ya mostró el análisis de los datos. En WTI, el HAR-RV-OVX y la GRU pasan y el GARCH no.
4. **El costo de capital es similar.** El VaR promedio de los tres modelos difiere menos de un 6 %. Con el mismo capital, el HAR-RV-OVX es el que mejor acierta la frecuencia de pérdidas en WTI.

**Relevancia para el negocio.** La mesa puede fijar su VaR al 95 % con el pronóstico del HAR-RV-OVX: el límite se excede con la frecuencia prometida y se ajusta a tiempo en las crisis. Para límites al 99 % debe usar un cuantil de colas pesadas (t de Student o cuantil empírico de los retornos estandarizados) en vez del normal.

## Lecciones aprendidas

- **Datos.** Las fuentes públicas cambian: Yahoo Finance revisa precios históricos y el WTI tuvo un precio negativo en abril de 2020. La copia en caché, la purga entre bloques y el escalado ajustado solo con entrenamiento fueron necesarios para que las comparaciones fueran limpias y reproducibles.
- **Modelamiento.** Un buen puntaje de validación no garantiza el de prueba: la TCN fue la mejor en validación (dominada por el COVID) y de las peores en prueba. Elegir por estabilidad, promediar semillas y comparar con pruebas de significancia evitó escoger un modelo por suerte.
- **Implementación.** Los pesos de la GRU de la fase 3 no se habían guardado y hubo que reentrenarla para desplegarla. Desde el inicio conviene versionar los artefactos que necesita la inferencia y probar que el despliegue reproduce las métricas del reporte, como hacen ahora las pruebas automáticas.
- **Recomendación para futuros proyectos.** Construir primero una referencia fuerte y fácil de explicar (aquí el HAR-RV-OVX). Un modelo complejo debe ganarle con diferencia significativa para justificar su costo.

## Impacto del proyecto

- **Para la mesa de riesgo:** un pronóstico diario de la volatilidad a 1, 5 y 22 días, con dos modelos independientes, que supera al GARCH(1,1) y produce un VaR al 95 % validado sobre casi cinco años, incluidos los choques de 2022 y 2026.
- **Áreas de mejora:**
  - Usar un cuantil de colas pesadas para el VaR al 99 %.
  - Reentrenar periódicamente. Hoy los parámetros quedan fijos desde 2018.
  - Validar con walk-forward en vez de un solo bloque.
  - Entrenar las redes con una pérdida tipo QLIKE.
  - Pasar del prototipo local a un servicio monitoreado.
- **Oportunidades:** agregar variables que el OVX no resume (curva de futuros, posicionamiento, noticias) es la vía más probable para que el Deep Learning supere al modelo lineal.

## Conclusiones

- Los criterios de éxito del Project Charter se cumplen. Todos los modelos se evaluaron con el mismo esquema sin fuga, con métricas, pruebas de significancia, análisis por régimen y backtest sobre el histórico.
- La respuesta a la pregunta del proyecto es que no: con estas variables, el Deep Learning no mejora al HAR-RV-OVX. Sí mejora al GARCH, la referencia estándar. El Charter anticipó este resultado como válido.
- El modelo recomendado es el HAR-RV-OVX, con la GRU como segunda opinión. Ambos están desplegados y su VaR al 95 % pasa el backtest.

## Agradecimientos

Al equipo, Erika Katherin Olivera Parrado, Dario Andres Acero Guerrero y Jhon Anderson Bermudez Hurtado, y al tutor Juan Sebastian Malagon, por su acompañamiento durante el programa MLDS de la Universidad Nacional de Colombia.
