# Extracción y selección de características

Este documento describe qué variables entran a los modelos y por qué. Todos los modelos de la fase 3, tanto los econométricos como los de Deep Learning, usan el resultado de este paso.

## Código

| Archivo | Contenido |
|---|---|
| [`src/volatilidad/features/extraccion.py`](../../src/volatilidad/features/extraccion.py) | Construye las 15 características candidatas, el objetivo y el bloque de cada fecha. |
| [`src/volatilidad/features/seleccion.py`](../../src/volatilidad/features/seleccion.py) | Las cuatro técnicas de selección, la votación, el ranking de consenso y la verificación walk-forward. |
| [`src/volatilidad/features/conjuntos.py`](../../src/volatilidad/features/conjuntos.py) | Prepara los conjuntos para los modelos: escalado, ventanas para los modelos secuenciales y vectores planos para el MLP. |
| [`scripts/features/main.py`](../../scripts/features/main.py) | Script que se ejecuta: aplica todo lo anterior a WTI y Brent y guarda los resultados. |

```bash
python scripts/features/main.py               # requiere data/raw (scripts/data_acquisition/main.py)
python scripts/features/main.py --min-votos 2 # criterio de votación más permisivo
```

Salidas: `data/processed/caracteristicas_<activo>.csv` (todas las candidatas, el objetivo y el bloque) y `data/processed/seleccion_<activo>.json` (las variables elegidas). Las tablas de cada técnica quedan en [`tablas/`](tablas/) y las figuras en [`figuras/`](figuras/).

## 1. Extracción: características candidatas

Se parte de las 9 variables de la fase 2 ([definición de los datos](../data/data_definition.md#3-variables-de-entrada-conocidas-al-cierre-del-día-t)) y se agregan 6 derivadas. Cada una responde a un hecho conocido de la volatilidad. Todas se calculan con información disponible al cierre del día t.

| Variable nueva | Cálculo | Motivación |
|---|---|---|
| `ret_neg` | min(retorno, 0) | Efecto apalancamiento: las caídas del precio suben más la volatilidad que las subidas. |
| `vpas_66d` | Desviación de los retornos de los últimos 66 días, anualizada | Memoria larga: el EDA encontró autocorrelación significativa hasta 60 días. Completa los componentes diario, semanal y mensual del HAR con uno trimestral. |
| `vpark_5d`, `vpark_22d` | Volatilidad de Parkinson: √(promedio de ln(máx/mín)² / 4 ln 2) a 5 y 22 días | Usa el máximo y el mínimo del día, no solo el cierre. Es un estimador más eficiente de la volatilidad que la desviación de cierre a cierre. |
| `prima_vol` | log(OVX) − log(volatilidad realizada a 22 días) | Prima de volatilidad: si la volatilidad implícita está muy por encima de la realizada, el mercado espera más turbulencia. |
| `d_log_ovx_5d` | Cambio de log(OVX) en 5 días | Dirección en la que se mueve la expectativa del mercado. |

La partición es la misma de la fase 2 (entrenamiento hasta 2018, validación 2019-2021 y prueba desde 2022, con purga de 22 días). Las variables nuevas pueden tener nulos propios. Por ejemplo, `vpas_66d` tarda 66 días en arrancar y en reponerse después del precio negativo de abril de 2020. Por eso cada modelo descarta solo las filas nulas de las variables que usa.

## 2. Selección: cuatro técnicas

Todas las técnicas se ajustan solo con el bloque de **entrenamiento**, con las variables recortadas y estandarizadas igual que en la fase 2 y con el objetivo en escala `log(1 + vol)`. El bloque de prueba no se usa.

| Técnica | Tipo | Qué mide | Debilidad que compensan las otras |
|---|---|---|---|
| Correlación de Spearman | Filtro | Relación monótona entre la variable y el objetivo. No la distorsionan las colas pesadas. | No ve relaciones no monótonas. |
| Información mutua | Filtro | Cualquier dependencia, también no lineal. | Se infla con variables que cambian poco, como los inventarios semanales, que son constantes durante una semana. |
| Lasso (L1) | Embebida | Aporte de cada variable dentro de un modelo lineal conjunto. La penalización se elige con validación cruzada temporal (`TimeSeriesSplit`, 5 cortes). Las que no aportan quedan con coeficiente 0. | Entre variables muy correlacionadas elige una y anula las demás. |
| Importancia por permutación | Envoltura | Cuánto empeora el RMSE de **validación** de un gradient boosting si se desordena la variable. Premia a las variables que generalizan a un periodo que el modelo no vio. | Subestima las variables redundantes: si se permuta una, el modelo usa su pareja. |

![Selección WTI](figuras/caracteristicas_wti.png)

![Selección Brent](figuras/caracteristicas_brent.png)

## 3. Decisión: votación de 3 de 4 técnicas

Cada técnica vota por las variables que considera relevantes, con el promedio de los tres horizontes:

- **Spearman:** |ρ| ≥ 0,2. Por debajo, la relación se considera despreciable.
- **Información mutua y permutación:** al menos el 10 % del puntaje de la variable más importante. El umbral es relativo para que no voten variables con puntajes positivos pero del tamaño del ruido.
- **Lasso:** coeficiente distinto de 0 en al menos un horizonte.

Se seleccionan las variables con **al menos 3 de 4 votos**. Usar varias técnicas evita que la decisión dependa del sesgo de una sola.

| Variable | WTI | Brent | Decisión |
|---|---|---|---|
| `log_ovx` | 4 | 4 | Seleccionada en ambos |
| `vpark_22d` | 4 | 4 | Seleccionada en ambos |
| `vpark_5d` | 3 | 3 | Seleccionada en ambos |
| `rango` | 3 | 3 | Seleccionada en ambos |
| `vpas_66d` | 3 | 3 | Seleccionada en ambos |
| `prima_vol` | 3 | 1 | Solo WTI |
| `log_vix` | 2 | 3 | Solo Brent |
| `vpas_22d`, `vpas_5d`, `ret_abs` | 2 | 2 | Descartadas |
| `ret`, `inv_cambio` | 2 | 1 | Descartadas |
| `ret_neg`, `d_log_ovx_5d`, `dias_sin_mercado` | ≤ 1 | ≤ 1 | Descartadas |

**Variables seleccionadas:**

- **WTI (6):** `log_ovx`, `vpark_22d`, `vpark_5d`, `rango`, `vpas_66d`, `prima_vol`
- **Brent (6):** `log_ovx`, `vpark_22d`, `vpark_5d`, `rango`, `log_vix`, `vpas_66d`

El conjunto final tiene sentido económico. Combina la expectativa del mercado (OVX y, en Brent, VIX) con la volatilidad realizada a escalas diaria (`rango`), semanal (`vpark_5d`), mensual (`vpark_22d`) y trimestral (`vpas_66d`), que es la estructura del modelo HAR.

**Redundancia.** Los pares con |ρ| > 0,9 en entrenamiento son `vpas_22d`-`vpark_22d` (0,96 en WTI, 0,91 en Brent), `ret`-`ret_neg` (0,93) y, en WTI, `log_ovx`-`vpark_22d` (0,92). La votación resuelve los dos primeros: conserva `vpark_22d`, que usa más información del día (máximo y mínimo), y descarta `vpas_22d`, y descarta tanto `ret` como `ret_neg`. `log_ovx` y `vpark_22d` se conservan juntos porque miden cosas distintas: el OVX mira hacia adelante y la volatilidad de Parkinson hacia atrás.

**Variables de la fase 2 que salen.** `ret`, `inv_cambio` y `dias_sin_mercado` ya tenían una relación casi nula con el objetivo en el EDA. `vpas_5d` y `vpas_22d` quedan representadas por sus versiones de Parkinson. `ret_abs` es el componente diario más ruidoso, y `rango` lo reemplaza con más información.

## 4. Verificación walk-forward

Para comprobar que descartar variables no empeora el pronóstico, se compara el error de una regresión Ridge con validación walk-forward. Cada año de 2013 a 2021 se pronostica entrenando con todo lo anterior (menos una purga de 22 días). Así el resultado no depende solo del COVID. Se usa un modelo lineal porque, a diferencia de los árboles, puede extrapolar a niveles de volatilidad que no vio, como hacen las redes.

RMSE walk-forward en escala log (menor es mejor):

| Conjunto | WTI 1 d | WTI 5 d | WTI 22 d | Brent 1 d | Brent 5 d | Brent 22 d |
|---|---|---|---|---|---|---|
| Las 15 candidatas | 0,955 | 0,458 | 0,312 | 0,993 | 0,469 | 0,318 |
| **Seleccionadas (6)** | **0,949** | **0,448** | **0,307** | **0,988** | **0,464** | **0,314** |
| Solo `log_ovx` | 0,947 | 0,446 | 0,297 | 0,986 | 0,460 | 0,311 |

- **Las seleccionadas mejoran a las 15 candidatas** en los seis casos. Quitar 9 variables no pierde información y reduce el ruido.
- **El OVX solo es casi tan bueno.** En un modelo lineal, la volatilidad implícita ya resume casi toda la información de la realizada. Es un hallazgo conocido: el mercado de opciones incorpora la historia reciente en su expectativa. Aun así no se reduce todo a una variable, porque los modelos secuenciales pueden usar la historia de la volatilidad realizada de formas no lineales que un Ridge no captura. Esta pregunta queda abierta para el modelamiento: si las redes no superan a un modelo simple con OVX, también es un resultado.
- **Las diferencias son pequeñas** (menos del 4 %). La selección busca sobre todo un conjunto compacto y estable, no una gran ganancia de precisión.

## Limitaciones

- La información mutua sobrestima a `inv_cambio`: al ser constante durante una semana, el estimador por vecinos cercanos encuentra dependencia donde casi no la hay. La votación lo compensa, porque Spearman y Lasso no lo respaldan.
- La importancia por permutación es negativa para `vpas_66d` porque está muy correlacionada con `vpark_22d` y `log_ovx`: al permutarla, el modelo se apoya en ellas. Se selecciona por las otras tres técnicas.
- La selección se hizo con un esquema de validación fijo (validación 2019-2021). Un cambio de régimen fuerte en la prueba podría cambiar la importancia relativa de las variables.
