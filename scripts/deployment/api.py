"""API de pronóstico de volatilidad del WTI y del Brent.

No calcula nada nuevo: expone por HTTP el `Servicio` de volatilidad.deployment.inferencia.

Uso, desde la raíz del repositorio (requiere las claves en .env):
    pip install -e ".[api]"
    uvicorn --app-dir scripts/deployment api:app
Luego abrir http://localhost:8000/docs

Si la variable de entorno API_TOKEN tiene un valor, los pronósticos exigen ese token en la
cabecera X-API-Key. Si está vacía, la API queda abierta (solo para uso local).
"""

import os
import secrets
from contextlib import asynccontextmanager
from enum import Enum

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from volatilidad.database.fuentes import cargar_env
from volatilidad.deployment.artefactos import RAIZ
from volatilidad.deployment.inferencia import ErrorDatos, Servicio


class Activo(str, Enum):
    wti = "wti"
    brent = "brent"


class Horizontes(BaseModel):
    vol_1d: float
    vol_5d: float
    vol_22d: float


class Pronostico(BaseModel):
    activo: Activo
    fecha_dato: str
    unidad: str
    modelo_principal: str
    pronosticos: dict[str, Horizontes]
    advertencias: list[str]


@asynccontextmanager
async def ciclo_de_vida(app):
    """Carga los modelos una sola vez, al encender la API."""
    cargar_env(RAIZ / ".env")
    app.state.servicio = Servicio()
    yield


app = FastAPI(
    title="Volatilidad del petróleo",
    description="Volatilidad esperada del WTI y del Brent a 1, 5 y 22 días hábiles.",
    version="1.0.0",
    lifespan=ciclo_de_vida,
)
cabecera = APIKeyHeader(name="X-API-Key", auto_error=False)


def verificar_token(recibido: str | None = Security(cabecera)):
    esperado = os.environ.get("API_TOKEN")
    if esperado and not secrets.compare_digest((recibido or "").encode(), esperado.encode()):
        raise HTTPException(401, "Token inválido o ausente en la cabecera X-API-Key")


@app.get("/salud", summary="Estado del servicio")
def salud(request: Request):
    """Confirma que la API está encendida y qué modelos tiene cargados. No consulta las fuentes."""
    modelos = request.app.state.servicio.modelos
    return {"estado": "ok", "modelos": {a: list(m) for a, m in modelos.items()}}


@app.get("/pronostico/{activo}", response_model=Pronostico, summary="Pronóstico del día",
         dependencies=[Depends(verificar_token)],
         responses={401: {"description": "Token inválido"},
                    503: {"description": "Una fuente de datos falló y no hay copia local"}})
def pronostico(activo: Activo, request: Request):
    """Volatilidad esperada en % anualizado, desde la última sesión cerrada del mercado.

    `vol_1d` es el valor absoluto esperado del retorno del día siguiente; `vol_5d` y `vol_22d`
    son desviaciones estándar. `advertencias` avisa si se usaron datos atrasados.
    """
    try:
        return request.app.state.servicio.pronosticar(activo.value)
    except ErrorDatos as e:
        raise HTTPException(503, str(e))
