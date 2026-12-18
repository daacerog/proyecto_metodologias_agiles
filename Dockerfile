# API de pronóstico de volatilidad.
#   docker build -t volatilidad .
#   docker run --rm --env-file .env -p 127.0.0.1:8000:8000 volatilidad
# Las claves entran al encender (--env-file); nunca se copian a la imagen (ver .dockerignore).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=2 CUDA_VISIBLE_DEVICES=-1
WORKDIR /app

# Las dependencias van primero: si solo cambia el código, Docker no las reinstala.
COPY despliegue/requirements.txt despliegue/requirements.txt
RUN pip install --no-cache-dir -r despliegue/requirements.txt

COPY src src
COPY scripts/deployment scripts/deployment
COPY despliegue/artefactos despliegue/artefactos
ENV PYTHONPATH=/app/src

# Usuario sin privilegios; solo puede escribir la copia local de los datos.
RUN useradd --create-home servicio && mkdir -p data/despliegue && chown -R servicio data
USER servicio

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/salud', timeout=4)"
CMD ["uvicorn", "--app-dir", "scripts/deployment", "api:app", "--host", "0.0.0.0", "--port", "8000"]
