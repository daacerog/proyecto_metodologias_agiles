# Definición de los datos

## Origen de los datos

- [x] Especificar la fuente de los datos y la forma en que se obtuvieron.

Los datos vienen de tres fuentes públicas:

- **FRED**, la base de datos económicos de la Reserva Federal de St. Louis, publica los precios spot diarios de WTI (`DCOILWTICO`) y Brent (`DCOILBRENTEU`), originados en la EIA.
- **Yahoo Finance** aporta los futuros continuos de WTI (`CL=F`) y Brent (`BZ=F`) con apertura, máximo, mínimo y cierre, además de dos índices de volatilidad implícita: **OVX**, la volatilidad esperada del crudo calculada por CBOE, y **VIX**, la del mercado accionario.
- **EIA** (Administración de Información Energética de EE.UU.) aporta variables fundamentales como los inventarios semanales de crudo (serie `WCESTUS1`).

La información se obtiene por conexión programática:

- La API de FRED, con la librería `fredapi`.
- La API v2 de la EIA, con `requests`.
- La librería `yfinance` para Yahoo Finance.

Son series de tiempo financieras: precios e índices de volatilidad implícita en frecuencia diaria, e inventarios en frecuencia semanal. El período va de 2007 a la fecha de corte porque OVX existe desde ese año, y la ventana incluye los regímenes de volatilidad más relevantes para el problema: la crisis de 2008, la caída de 2014 a 2016, el precio negativo de WTI en abril de 2020 y el shock de 2022.

## Especificación de los scripts para la carga de datos

- [x] Especificar los scripts utilizados para la carga de los datos.

| Archivo | Contenido |
|---|---|
| [`src/volatilidad/database/fuentes.py`](../../src/volatilidad/database/fuentes.py) | Funciones reutilizables: `descargar_fred`, `descargar_yahoo`, `descargar_eia`, `cargar_con_cache` y `resumen_calidad`. |
| [`scripts/data_acquisition/main.py`](../../scripts/data_acquisition/main.py) | Script que se ejecuta: lee las claves, descarga (o lee de la caché) las tres fuentes, hace los chequeos de calidad y guarda el resumen. |

Ejecución, desde la raíz del repositorio y con el paquete instalado (`pip install -e .`):

```bash
python scripts/data_acquisition/main.py
python scripts/data_acquisition/main.py --fecha-fin 2026-11-20   # otra fecha de corte
```

**Credenciales.** FRED y EIA requieren una API key gratuita. Las claves se leen de las variables de entorno `FRED_API_KEY` y `EIA_API_KEY`, que pueden definirse en un archivo `.env` en la raíz del repositorio (ver `.env.example`). El archivo `.env` está excluido de git y las claves nunca se escriben en el código. Si no están definidas, el script las pide por consola, y solo cuando hace falta consultar la API: quien ya tenga la caché puede correrlo sin claves.

## Referencias a rutas o bases de datos origen y destino

- [x] Especificar las rutas o bases de datos de origen y destino para los datos.

### Rutas de origen de datos

- [x] Especificar la ubicación de los archivos de origen de los datos.
- [x] Especificar la estructura de los archivos de origen de los datos.
- [x] Describir los procedimientos de transformación y limpieza de los datos.

| Fuente | Ubicación | Series | Estructura de la respuesta |
|---|---|---|---|
| FRED | API de FRED (`fredapi`) | `DCOILWTICO`, `DCOILBRENTEU` | Una serie por código, indexada por fecha. |
| Yahoo Finance | `yfinance` | `CL=F`, `BZ=F`, `^OVX`, `^VIX` | Tabla OHLC diaria por ticker, con fechas con zona horaria. |
| EIA | `https://api.eia.gov/v2/petroleum/stoc/wstk/data/` | `WCESTUS1` (frecuencia semanal) | JSON con una lista de registros (`period`, `value`) en `response.data`. |

Transformaciones aplicadas en la carga:

- Las series se renombran con nombres claros (`wti_spot`, `wti_fut_close`, `ovx_close`, `inv_crudo`, etc.).
- De Yahoo Finance se conservan solo apertura, máximo, mínimo y cierre, y las fechas se dejan sin zona horaria para poder alinearlas con FRED.
- De la EIA se convierte `period` a fecha y `value` a número.
- No se imputan nulos ni se eliminan registros en esta fase. Los chequeos de calidad (rango de fechas por columna, valores válidos y nulos, mínimo y máximo, índice ordenado y sin duplicados) quedan registrados para la fase de preprocesamiento.
- Se conservan los precios negativos de WTI del 20 de abril de 2020, que son reales. Se tendrán en cuenta al construir el objetivo de volatilidad.

### Base de datos de destino

- [x] Especificar la base de datos de destino para los datos.
- [x] Especificar la estructura de la base de datos de destino.
- [x] Describir los procedimientos de carga y transformación de los datos en la base de datos de destino.

El destino es una caché local de archivos CSV en `data/raw/`, que está excluida de git.

| Archivo | Contenido |
|---|---|
| `data/raw/fred_spot_<inicio>_<fin>.csv` | Precios spot de FRED. |
| `data/raw/yahoo_mercado_<inicio>_<fin>.csv` | Futuros, OVX y VIX de Yahoo Finance. |
| `data/raw/eia_inventarios_<inicio>_<fin>.csv` | Inventarios semanales de la EIA. |
| `data/raw/resumen_calidad_<inicio>_<fin>.csv` | Resultado de los chequeos de calidad. |

Cada CSV tiene la columna `fecha` como índice y una columna por variable (ver [`data_dictionary.md`](data_dictionary.md)). Si un archivo ya existe, se lee de ahí y no se llama a la API; si no, se descarga y se guarda para la próxima vez. El nombre incluye las fechas del período, de modo que al cambiar la fecha de corte no se reutilizan datos viejos por error. Así el proceso sigue funcionando aunque una fuente falle ese día.

## Preprocesamiento y preparación para el modelado

- [x] Especificar los scripts de preprocesamiento.
- [x] Describir las decisiones de limpieza, tratamiento de extremos y preparación.

| Archivo | Contenido |
|---|---|
| [`src/volatilidad/preprocessing/limpieza.py`](../../src/volatilidad/preprocessing/limpieza.py) | Ventana común, anulación de precios no positivos, chequeo OHLC y tratamiento de nulos según su origen. |
| [`src/volatilidad/preprocessing/extremos.py`](../../src/volatilidad/preprocessing/extremos.py) | Detección de extremos con z-score robusto y clasificación por episodio de mercado. |
| [`src/volatilidad/preprocessing/preparacion.py`](../../src/volatilidad/preprocessing/preparacion.py) | Objetivo, variables de entrada, partición temporal, recorte de extremos, escalado y ventanas. |
| [`scripts/preprocessing/main.py`](../../scripts/preprocessing/main.py) | Script que se ejecuta: aplica todo lo anterior a WTI y Brent y guarda los resultados. |

```bash
python scripts/preprocessing/main.py                    # ventanas de 60 días
python scripts/preprocessing/main.py --largo-ventana 20 # otro largo de ventana
```

### 1. Limpieza

| Paso | Decisión | Resultado (corte 2026-11-23) |
|---|---|---|
| Ventana común | Se recortan las tablas a la fecha en que todas las series diarias tienen datos. | Desde 2007-07-30 (inicio de Brent futuro). |
| Precios ≤ 0 | Se anulan, porque el logaritmo no está definido. En los futuros se anula el día completo (OHLC). El retorno del primer día después se deja nulo, porque abarcaría varios días. | `wti_spot` 2020-04-20; `wti_fut` 2020-04-20 y 2020-04-21. |
| Festivos (EE. UU., NYSE, Inglaterra) | No se rellenan: son días sin mercado, no datos perdidos. Se representan con la variable `dias_sin_mercado`. | 352 nulos en total. |
| Huecos aislados de la fuente | Interpolación lineal en log-precio (media geométrica de los vecinos). | 55 días. |
| Rachas de 2 o más días | Se completan con el otro instrumento del mismo crudo (spot ↔ futuro), porque ningún método de interpolación rinde bien en tramos largos. | 54 días (p. ej., 12 días de Brent futuro desde 2009-04-15). |
| OHLC inconsistente | En 69 días de Brent (2007-2015) el cierre queda fuera de [mínimo, máximo] porque es el precio de liquidación. En 88 días (2008-2019) O = H = L = C. No se anula el cierre; solo se corrige el rango diario (ver variables). | Sin pérdida de días. |

### 2. Objetivo

Volatilidad realizada futura, en % anualizado (×√252×100), a partir de los retornos logarítmicos del cierre del futuro:

- `<activo>_vol_1d`: |retorno del día siguiente|.
- `<activo>_vol_5d`, `<activo>_vol_22d`: desviación estándar de los retornos de los 5 y 22 días siguientes.

Se construye para WTI y para Brent.

### 3. Variables de entrada (conocidas al cierre del día t)

| Variable | Descripción |
|---|---|
| `ret` | Retorno logarítmico del día, en %. |
| `ret_abs` | Valor absoluto del retorno, anualizado. |
| `vpas_5d`, `vpas_22d` | Volatilidad realizada pasada a 5 y 22 días, anualizada. |
| `rango` | ln(máximo / mínimo) del día, anualizado, ampliado para incluir apertura y cierre. Si el OHLC falta o es plano se usa `ret_abs`. |
| `log_ovx`, `log_vix` | Volatilidad implícita en logaritmo, que reduce la cola derecha. |
| `inv_cambio` | Cambio logarítmico semanal de inventarios, desplazado 6 días por el rezago de publicación de la EIA (no se usa antes de estar disponible). |
| `dias_sin_mercado` | Días calendario desde la observación anterior (fines de semana y festivos). |

### 4. Partición temporal

Es cronológica, no aleatoria, y cada bloque contiene al menos un episodio de estrés:

| Bloque | Fechas | Episodios |
|---|---|---|
| Entrenamiento | 2007-07-30 a 2018-12-31 | 2008, 2014-2016 |
| Validación | 2019-01-01 a 2021-12-31 | COVID y WTI negativo |
| Prueba | Desde 2022-01-01 | Invasión de Ucrania |

Las últimas 22 fechas de entrenamiento y de validación se eliminan (**purga**), porque su objetivo a 22 días usa retornos del bloque siguiente.

### 5. Valores extremos: identificación y decisión

**Identificación.** Un valor es extremo si su z-score robusto, |x − mediana| / (1,4826 × MAD), es mayor que 5. Se usan la mediana y la MAD porque con colas pesadas la media y la desviación estándar quedan infladas por los mismos extremos. Cada extremo se cruza con una lista de episodios conocidos (2008, 2011, 2014-2016, 2020, 2022, 2025). El detalle queda en `data/processed/extremos_<activo>.csv`.

| Serie (WTI) | Extremos | % del total | % dentro de episodios conocidos |
|---|---|---|---|
| Retorno diario | 48 | 0,99 % | 83,3 % |
| Volatilidad 1 día | 97 | 2,00 % | 75,3 % |
| Volatilidad 5 días | 108 | 2,23 % | 77,8 % |
| Volatilidad 22 días | 113 | 2,35 % | 69,9 % |

**Decisión.**

1. **Valores imposibles** (precios ≤ 0, que no admiten logaritmo): se anulan (paso 1).
2. **Extremos reales en el objetivo: se conservan.** Son episodios de mercado verificables, y son justo los días que más importan a la mesa de riesgo. Eliminarlos haría que el modelo subestimara el riesgo cuando más se necesita. Para que no dominen la pérdida, el modelo se entrena con el objetivo en escala `log(1 + vol)`, sin recortarlo. Además, hasta el 7 % de los valores de validación (COVID) superan el máximo de entrenamiento, lo que obliga a que el modelo pueda extrapolar y no admite recortar el objetivo.
3. **Extremos en las entradas: se recortan (winsorización)** a los percentiles 0,5 y 99,5 **de entrenamiento**. Así unos pocos días no dominan la media y la desviación del escalado ni saturan las activaciones de la red. Se recortan unas 30 observaciones por variable en entrenamiento. `dias_sin_mercado` no se recorta.

### 6. Escalado

Estandarización (media 0, desviación 1) de las entradas, con media y desviación calculadas **solo con entrenamiento** después del recorte. Los parámetros quedan en `data/processed/preprocesador_<activo>.json` para aplicarlos igual en validación, prueba y despliegue.

### 7. Ventanas de entrada

Para cada fecha t, la entrada es la matriz de las últimas `L` filas de variables escaladas que terminan en t (por defecto L = 60 días de mercado, unos tres meses), y la salida son los tres horizontes del objetivo en escala logarítmica. La ventana puede empezar en el bloque anterior, porque solo usa información pasada, pero el objetivo siempre pertenece al bloque.

| Bloque | WTI (X, Y) | Brent (X, Y) |
|---|---|---|
| Entrenamiento | (2772, 60, 9), (2772, 3) | (2772, 60, 9), (2772, 3) |
| Validación | (689, 60, 9), (689, 3) | (735, 60, 9), (735, 3) |
| Prueba | (1208, 60, 9), (1208, 3) | (1209, 60, 9), (1209, 3) |

WTI tiene menos muestras de validación porque los retornos alrededor del precio negativo de abril de 2020 quedan nulos, y con ellos las ventanas que los incluyen.

### Archivos de salida (`data/processed/`, excluido de git)

| Archivo | Contenido |
|---|---|
| `datos_limpios.csv` | Spot, mercado e inventarios limpios. |
| `marcas_imputacion.csv` | Fechas interpoladas o completadas con respaldo, por serie. |
| `dataset_<activo>.csv` | Variables, objetivo y bloque de cada fecha. |
| `extremos_<activo>.csv` | Días extremos, su z-score robusto y su episodio. |
| `preprocesador_<activo>.json` | Límites de recorte y parámetros de escalado. |
| `ventanas_<activo>_L<largo>.npz` | `X_*`, `Y_*` y `fechas_*` por bloque, listos para Keras o PyTorch. |
