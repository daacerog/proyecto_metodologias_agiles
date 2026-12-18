# Despliegue de modelos

El modelo se entrega como una API web que corre en un contenedor de Docker. Al consultarla, descarga los datos más recientes y responde la volatilidad esperada del WTI y del Brent a 1, 5 y 22 días hábiles. Es un **prototipo reproducible en un solo equipo**, no un sistema en producción.

## Infraestructura

- **Nombre del modelo:** Volatilidad del petróleo WTI y Brent. Entrega dos pronósticos por crudo:
  - **HAR-RV-OVX (principal):** el modelo recomendado para operar en el [reporte del modelo final](../modeling/model_report.md).
  - **GRU (segunda opinión):** el modelo final de Deep Learning. Es el promedio de 3 redes entrenadas con semillas distintas.
- **Plataforma de despliegue:** contenedor de Docker con una API en FastAPI (servidor Uvicorn), en un equipo local. No usa servicios de nube, así que no tiene costo.

### Requisitos técnicos

| Componente | Requisito |
|---|---|
| Software | Docker. Sin Docker: Python 3.11 |
| Bibliotecas | Versiones fijas en [`despliegue/requirements.txt`](../../despliegue/requirements.txt) (TensorFlow, Keras, pandas, statsmodels, arch, FastAPI, entre otras) |
| Memoria | Unos 400 MB en uso; se recomienda 1 GB libre |
| Disco | Unos 3 GB para la imagen |
| GPU | No se necesita |
| Red | Salida a internet hacia FRED, Yahoo Finance y la EIA |

### Requisitos de seguridad

- **Claves fuera del código y de la imagen.** Las claves de FRED y EIA están en `.env`, que no se sube al repositorio ni se copia a la imagen (`.dockerignore`). Se pasan al encender el contenedor.
- **Acceso solo local.** El puerto se publica en `127.0.0.1`, de modo que otros equipos de la red no pueden entrar.
- **Autenticación opcional.** Si `API_TOKEN` tiene un valor, los pronósticos exigen ese token en la cabecera `X-API-Key`. Es obligatorio definirlo si la API se abre a otros equipos.
- **Cifrado.** Las consultas a las fuentes usan HTTPS. La API responde por HTTP; para abrirla a una red hay que ponerla detrás de un proxy con HTTPS.
- **Privilegios mínimos.** El proceso corre con un usuario sin privilegios, y los mensajes de error no incluyen las URL de las fuentes, que contienen las claves.
- **Datos.** Solo se usan datos públicos de mercado; no hay datos personales.

### Diagrama de arquitectura

```mermaid
flowchart LR
    U["Mesa de riesgo<br/>(navegador, Excel, otro sistema)"]
    subgraph C["Contenedor de Docker"]
        A["API<br/>(FastAPI)"]
        I["Inferencia<br/>(limpieza y variables)"]
        M["Modelos exportados<br/>(HAR-RV-OVX y GRU)"]
        D["Última copia<br/>de los datos"]
    end
    F["FRED, Yahoo Finance<br/>y EIA"]
    U -->|"pide un pronóstico"| A
    A --> I
    F -->|"datos recientes"| I
    I <-->|"guarda y reutiliza"| D
    M --> I
    A -->|"pronóstico (JSON)"| U
```

**Flujo de un pedido:**

1. La API recibe el crudo (`wti` o `brent`) y determina la última sesión cerrada del mercado. Las sesiones se dan por cerradas a las 18:00 de Nueva York; antes de esa hora se usa el día anterior, para no pronosticar con una sesión incompleta.
2. Se descargan los últimos dos años de datos, o se reutiliza la copia local si tiene menos de 6 horas y corresponde a la misma sesión.
3. Se aplican la misma limpieza y las mismas variables del entrenamiento.
4. Los dos modelos pronostican con los parámetros exportados, sin reentrenar.

## Código de despliegue

- **Archivo principal:** [`scripts/deployment/api.py`](../../scripts/deployment/api.py)

### Rutas de acceso a los archivos

| Ruta | Contenido |
|---|---|
| `scripts/deployment/api.py` | API |
| `scripts/deployment/pronosticar.py` | El mismo pronóstico desde la consola, sin API |
| `scripts/deployment/exportar.py` | Exporta los modelos entrenados a `despliegue/artefactos/` |
| `src/volatilidad/deployment/inferencia.py` | Descarga, copia local, variables y pronóstico |
| `src/volatilidad/deployment/artefactos.py` | Guardado y carga de los modelos |
| `despliegue/artefactos/<activo>/har.json` | Coeficientes y corrección de sesgo del HAR-RV-OVX |
| `despliegue/artefactos/<activo>/gru.json` | Variables, escalado y corrección de sesgo de la GRU |
| `despliegue/artefactos/<activo>/GRU_semilla*.keras` | Pesos de las 3 redes |
| `despliegue/requirements.txt` | Versiones de las bibliotecas de la imagen |
| `Dockerfile`, `.dockerignore` | Construcción de la imagen |
| `tests/` | Pruebas automáticas |

### Variables de entorno

| Variable | Obligatoria | Uso |
|---|---|---|
| `FRED_API_KEY` | Sí | Precios spot ([obtener clave](https://fred.stlouisfed.org/docs/api/api_key.html)) |
| `EIA_API_KEY` | Sí | Inventarios de crudo ([obtener clave](https://www.eia.gov/opendata/register.php)) |
| `API_TOKEN` | No | Token que exige la API. Vacío: API abierta, solo para uso local |

## Documentación del despliegue

### Instrucciones de instalación

Con Docker instalado y encendido:

```bash
git clone https://github.com/daacerog/proyecto_metodologias_agiles.git
cd proyecto_metodologias_agiles
cp .env.example .env            # y poner las claves, sin comillas
docker build -t volatilidad .   # unos minutos la primera vez
```

No hace falta descargar el histórico ni entrenar: los modelos exportados vienen en el repositorio.

### Instrucciones de configuración

1. Completar `.env` con las variables de la tabla anterior.
2. Encender el contenedor:

   ```bash
   docker run -d --name volatilidad --env-file .env -p 127.0.0.1:8000:8000 volatilidad
   ```

3. Comprobar que está encendido (los modelos tardan unos segundos en cargar):

   ```bash
   curl http://localhost:8000/salud
   ```

Para usar otro puerto se cambia el primer `8000`, por ejemplo `-p 127.0.0.1:9000:8000`. Para apagarlo: `docker rm -f volatilidad`.

### Instrucciones de uso

La forma más simple es abrir **http://localhost:8000/docs**, una página donde se prueba la API desde el navegador.

| Ruta | Respuesta |
|---|---|
| `GET /salud` | Estado y modelos cargados |
| `GET /pronostico/wti` | Pronóstico del WTI |
| `GET /pronostico/brent` | Pronóstico del Brent |

```bash
curl http://localhost:8000/pronostico/wti
curl -H "X-API-Key: <token>" http://localhost:8000/pronostico/wti   # si se definió API_TOKEN
```

Respuesta real, con datos hasta el 16 de diciembre de 2026:

```json
{
  "activo": "wti",
  "fecha_dato": "2026-12-16",
  "unidad": "% anualizado",
  "modelo_principal": "HAR-RV-OVX",
  "pronosticos": {
    "HAR-RV-OVX": {"vol_1d": 30.03, "vol_5d": 34.95, "vol_22d": 36.51},
    "GRU": {"vol_1d": 28.56, "vol_5d": 34.15, "vol_22d": 36.24}
  },
  "advertencias": []
}
```

**Cómo leerla:**

- `fecha_dato` es la última sesión usada. El pronóstico cubre los días hábiles siguientes.
- `vol_5d` y `vol_22d` son desviaciones estándar anualizadas. Para llevar `vol_22d` a una desviación diaria se divide entre √252: 36,51 % equivale a 2,3 % diario.
- `vol_1d` es el **valor absoluto esperado** del retorno del día siguiente, no una desviación estándar. Por eso suele ser menor, y no debe usarse directamente como desviación en un VaR.
- `advertencias` debe revisarse siempre: avisa si una fuente falló y se usaron datos anteriores.

**Cuando los dos modelos difieren.** En el bloque de prueba (2022-2026), la razón entre el pronóstico de la GRU y el del HAR-RV-OVX a 22 días estuvo, en el 90 % de los días, entre 0,86 y 1,16 en WTI y entre 0,89 y 1,24 en Brent, donde la GRU tiende a pronosticar un 9 % más. Una diferencia mayor al 25 % es poco común: 1 % de los días en WTI y 4 % en Brent. El 16 de diciembre de 2026 ocurrió en Brent (33,3 % el HAR-RV-OVX y 43,3 % la GRU). En esos casos se recomienda mantener el HAR-RV-OVX como referencia y tomar el pronóstico con más cautela, por ejemplo revisando el límite de pérdida con ambos valores.

**Errores posibles:**

| Código | Causa | Qué hacer |
|---|---|---|
| 401 | Falta el token o no es correcto | Enviar la cabecera `X-API-Key` |
| 422 | El crudo no es `wti` ni `brent` | Corregir la dirección |
| 503 | Una fuente falló y no hay copia local | Leer el mensaje: suele ser una clave inválida o falta de internet |

### Instrucciones de mantenimiento

- **Fallas de las fuentes.** Cada descarga se intenta 3 veces. Si sigue fallando, se usa la última copia y se advierte. La copia vive en el contenedor y se pierde al borrarlo; para conservarla se agrega `-v volatilidad_datos:/app/data/despliegue` al encenderlo.
- **Revisión.** `docker logs volatilidad` muestra los pedidos y errores, y `docker ps` indica si el contenedor está sano (`healthy`).
- **Reentrenamiento.** Los parámetros se estimaron con datos hasta 2018. Se recomienda comparar periódicamente los pronósticos con la volatilidad observada y reentrenar si el QLIKE empeora frente al del reporte. Para actualizar los modelos se siguen los pasos 3 a 9 del [README](../../README.md#cómo-ejecutarlo) y después:

  ```bash
  python scripts/deployment/exportar.py   # verifica que los pesos coincidan con el reporte
  pytest
  docker build -t volatilidad .
  ```

- **Bibliotecas.** Si se cambia una versión en `despliegue/requirements.txt`, se corren las pruebas y se comparan los pronósticos antes y después.

### Limitaciones

- Atiende a un equipo pequeño: los pedidos se procesan de a uno.
- No guarda un historial de pronósticos ni envía alertas.
- Depende de Yahoo Finance, que no ofrece garantía de servicio y a veces corrige precios pasados.
