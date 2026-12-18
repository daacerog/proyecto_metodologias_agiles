"""Pruebas de la API con un servicio falso: no usan internet ni cargan los modelos."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "deployment"))
import api
from volatilidad.deployment.inferencia import ErrorDatos


class ServicioFalso:
    modelos = {"wti": {"HAR-RV-OVX": None}, "brent": {"HAR-RV-OVX": None}}

    def pronosticar(self, activo):
        if activo == "brent":
            raise ErrorDatos("yahoo_mercado: no se pudo descargar")
        return {"activo": activo, "fecha_dato": "2026-12-16", "unidad": "% anualizado",
                "modelo_principal": "HAR-RV-OVX", "advertencias": [],
                "pronosticos": {"HAR-RV-OVX": {"vol_1d": 30, "vol_5d": 35, "vol_22d": 36}}}


@pytest.fixture
def cliente(monkeypatch):
    monkeypatch.setattr(api, "Servicio", ServicioFalso)
    monkeypatch.setattr(api, "cargar_env", lambda ruta: None)
    monkeypatch.delenv("API_TOKEN", raising=False)
    with TestClient(api.app) as c:
        yield c


def test_salud_y_pronostico(cliente):
    assert cliente.get("/salud").json()["estado"] == "ok"
    r = cliente.get("/pronostico/wti")
    assert r.status_code == 200
    assert r.json()["pronosticos"]["HAR-RV-OVX"]["vol_22d"] == 36


def test_errores(cliente):
    assert cliente.get("/pronostico/oro").status_code == 422
    r = cliente.get("/pronostico/brent")
    assert r.status_code == 503 and "yahoo_mercado" in r.json()["detail"]


def test_token(cliente, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "clave-de-prueba")
    assert cliente.get("/pronostico/wti").status_code == 401
    assert cliente.get("/pronostico/wti", headers={"X-API-Key": "otra"}).status_code == 401
    ok = cliente.get("/pronostico/wti", headers={"X-API-Key": "clave-de-prueba"})
    assert ok.status_code == 200
    assert cliente.get("/salud").status_code == 200
