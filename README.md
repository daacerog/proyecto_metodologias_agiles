# Pronóstico de la volatilidad del petróleo WTI y Brent con Deep Learning

Proyecto aplicado del Programa de Formación en Machine Learning y Data Science (MLDS) de la Universidad Nacional de Colombia, desarrollado con la metodología TDSP (Team Data Science Process).

## Descripción

El proyecto pronostica la **volatilidad realizada** del barril de petróleo WTI y Brent a **1, 5 y 22 días hábiles**. El beneficiario es la mesa de riesgo de una empresa productora y comercializadora de crudo, que usa la volatilidad esperada para fijar su límite de pérdida (VaR) y decidir cuánta exposición cubrir con futuros.

Se comparan modelos de Deep Learning (MLP, LSTM, GRU, TCN, Transformer encoder y un híbrido GARCH-LSTM) contra las referencias econométricas estándar GARCH y HAR-RV. El resultado queda abierto: si los modelos econométricos superan al Deep Learning, también es un hallazgo válido.

El detalle está en el [Project Charter](docs/business_understanding/project_charter.md).

## Equipo

- Erika Katherin Olivera Parrado
- Dario Andres Acero Guerrero
- Jhon Anderson Bermudez Hurtado

**Tutor:** Juan Sebastian Malagon

## Datos

Series de tiempo financieras públicas desde 2007, obtenidas por API:

| Fuente | Series | Frecuencia |
|---|---|---|
| [FRED](https://fred.stlouisfed.org/) | Precios spot de WTI y Brent | Diaria |
| [Yahoo Finance](https://finance.yahoo.com/) | Futuros continuos de WTI y Brent (OHLC), índices de volatilidad implícita OVX y VIX | Diaria |
| [EIA](https://www.eia.gov/opendata/) | Inventarios de crudo de EE.UU. | Semanal |

Más información en la [definición de los datos](docs/data/data_definition.md) y el [diccionario de datos](docs/data/data_dictionary.md).

## Estructura del repositorio

```
├── docs/
│   ├── business_understanding/   # Project Charter
│   ├── data/                     # Definición, diccionario y resumen de los datos
│   ├── modeling/                 # Características, línea base, modelo final, tablas y figuras
│   ├── deployment/               # Documentación de despliegue
│   └── acceptance/               # Reporte de salida y backtest del VaR
├── scripts/                      # Scripts que se ejecutan, uno por etapa
│   ├── data_acquisition/         # Carga de datos
│   ├── eda/
│   ├── features/                 # Extracción y selección de características
│   ├── preprocessing/
│   ├── training/                 # baseline.py (referencias) y main.py (Deep Learning)
│   ├── evaluation/               # Comparación de los modelos y backtest del VaR
│   └── deployment/               # Exportar los modelos y pronosticar con datos del día
├── src/volatilidad/              # Paquete de Python con la implementación
│   ├── database/                 # Descarga y caché de las fuentes de datos
│   ├── preprocessing/            # Limpieza, objetivo, partición, escalado y ventanas
│   ├── features/                 # Características candidatas, selección y conjuntos para los modelos
│   ├── models/                   # Modelos econométricos y redes neuronales
│   ├── evaluation/               # Métricas, Diebold-Mariano, régimen y backtest del VaR
│   └── deployment/               # Carga de los modelos exportados e inferencia diaria
├── despliegue/artefactos/        # Modelos exportados (coeficientes, escalado y pesos)
├── tests/                        # Pruebas del despliegue y del backtest
├── .env.example                  # Plantilla de las API keys
└── pyproject.toml
```

## Cómo ejecutarlo

1. Crear el entorno e instalar el paquete:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```

2. Configurar las API keys. FRED y EIA requieren una clave gratuita:
   - FRED: https://fred.stlouisfed.org/docs/api/api_key.html
   - EIA: https://www.eia.gov/opendata/register.php

   ```bash
   cp .env.example .env
   # editar .env y poner las claves después del "="
   ```

   El archivo `.env` no se sube al repositorio.

3. Descargar los datos:

   ```bash
   python scripts/data_acquisition/main.py
   ```

   Los datos se guardan como CSV en `data/raw/` (no se sube al repositorio). Si un archivo ya existe, se lee de ahí y no se vuelve a consultar la API. Para usar otra fecha de corte: `--fecha-fin AAAA-MM-DD`.

4. Preprocesar los datos (limpieza, objetivo, partición temporal, escalado y ventanas):

   ```bash
   python scripts/preprocessing/main.py
   ```

   Los resultados quedan en `data/processed/`. Las decisiones están en la [definición de los datos](docs/data/data_definition.md#preprocesamiento-y-preparación-para-el-modelado).

5. Ejecutar el análisis exploratorio:

   ```bash
   python scripts/eda/main.py
   ```

   Las figuras quedan en `docs/data/figuras/` y las tablas en `docs/data/tablas/`. Los hallazgos están en el [reporte de datos](docs/data/data_summary.md).

6. Extraer y seleccionar las características:

   ```bash
   python scripts/features/main.py
   ```

   Construye 15 características candidatas, las evalúa con cuatro técnicas de selección (Spearman, información mutua, Lasso e importancia por permutación) y guarda las elegidas en `data/processed/seleccion_<activo>.json`. La justificación está en [extracción y selección de características](docs/modeling/feature_engineering.md).

7. Entrenar los modelos de referencia (Persistencia, GARCH(1,1), HAR-RV y HAR-RV-OVX):

   ```bash
   python scripts/training/baseline.py
   ```

   Guarda los pronósticos en `data/predicciones/` y las tablas y figuras en `docs/modeling/`. Los resultados están en el [reporte de línea base](docs/modeling/baseline_models.md).

8. Entrenar los modelos de Deep Learning (MLP, LSTM, GRU, TCN, Transformer y GARCH-LSTM):

   ```bash
   python scripts/training/main.py                          # ~1,5 h en CPU
   python scripts/training/main.py --modelos GRU --activos wti   # solo una parte
   ```

   Hace una búsqueda aleatoria de hiperparámetros y promedia 3 semillas por modelo. Usa la GPU automáticamente si TensorFlow la encuentra (en Windows, solo dentro de WSL2 y con `pip install "tensorflow[and-cuda]"`).

9. Comparar todos los modelos:

   ```bash
   python scripts/evaluation/main.py --referencia HAR-RV-OVX
   ```

   Calcula MAE, RMSE, RMSE_log y QLIKE, la prueba de Diebold-Mariano y el desempeño por régimen. Los resultados están en el [reporte del modelo final](docs/modeling/model_report.md).

   Para el backtest del VaR a 1 día con los modelos desplegados (pruebas de Kupiec y Christoffersen), después del paso 7:

   ```bash
   python scripts/evaluation/backtest_var.py
   ```

   Los resultados y su interpretación están en el [informe de salida](docs/acceptance/exit_report.md).

10. Pronosticar con los datos del día (requiere solo los pasos 1 y 2, porque los modelos exportados están en el repositorio):

    ```bash
    python scripts/deployment/pronosticar.py
    ```

    Descarga los últimos dos años de datos y entrega la volatilidad esperada a 1, 5 y 22 días desde la última sesión cerrada. Si una fuente falla, usa la última copia descargada y lo advierte. Los detalles están en la [documentación del despliegue](docs/deployment/deploymentdoc.md).

11. Volver a exportar los modelos, si se reentrenan, y correr las pruebas:

    ```bash
    python scripts/deployment/exportar.py
    pip install -e ".[dev]"
    pytest
    ```

    Exporta el HAR-RV-OVX y, si sus pesos están en `data/modelos/`, también la GRU.

12. Encender la API de pronóstico con Docker:

    ```bash
    docker build -t volatilidad .
    docker run --rm --env-file .env -p 127.0.0.1:8000:8000 volatilidad
    ```

    Luego abrir http://localhost:8000/docs. La instalación, el uso y el mantenimiento están en la [documentación del despliegue](docs/deployment/deploymentdoc.md).

## Resultados

- **Variables de entrada:** de 15 candidatas se seleccionan 6 por crudo. Combinan la volatilidad implícita (OVX) con la volatilidad realizada diaria, semanal, mensual y trimestral.
- **Mejor modelo de referencia:** HAR-RV-OVX. Supera al GARCH(1,1) con diferencia significativa en los tres horizontes y en ambos crudos.
- **Modelo final de Deep Learning:** GRU. Supera al GARCH en 5 de 6 casos y empata estadísticamente con el HAR-RV-OVX en los 6 (QLIKE a 22 días de 0,153 frente a 0,148 en WTI).
- **Backtest del VaR a 1 día (2022-2026):** al 95 %, el HAR-RV-OVX, la GRU y el GARCH pasan las pruebas de Kupiec y Christoffersen en ambos crudos. Al 99 % sobran excepciones por las colas pesadas del crudo. Detalle en el [informe de salida](docs/acceptance/exit_report.md).
- **Conclusión:** el Deep Learning mejora a la referencia estándar de la industria (GARCH), pero no a un modelo lineal que incluye el OVX. Para operar se recomienda el HAR-RV-OVX, y la GRU como segunda opinión en turbulencia.

## Avance

| Etapa | Fechas | Estado |
|---|---|---|
| 1. Entendimiento del negocio y carga de datos | 23 al 29 de noviembre de 2026 | Entregada |
| 2. Preprocesamiento, modelos de referencia y primeros modelos de DL | 30 de noviembre al 6 de diciembre de 2026 | Entregada (los modelos se completaron en la etapa 3) |
| 3. Modelamiento avanzado | 7 al 13 de diciembre de 2026 | Entregada |
| 4. Evaluación y entrega final | 14 al 20 de diciembre de 2026 | Entregada |

---

Estructura basada en la [plantilla TDSP](https://github.com/mindlab-unal/tdsp_template) del programa MLDS.
