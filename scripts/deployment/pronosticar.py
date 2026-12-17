"""Pronóstico del día desde la consola, con datos recién descargados.

Uso, desde la raíz del repositorio (requiere las claves en .env):
    python scripts/deployment/pronosticar.py
    python scripts/deployment/pronosticar.py --activos wti
"""

import argparse
import json

from volatilidad.database.fuentes import cargar_env
from volatilidad.deployment import artefactos as art
from volatilidad.deployment.inferencia import ErrorDatos, Servicio


def main():
    parser = argparse.ArgumentParser(description="Pronóstico de volatilidad del día")
    parser.add_argument("--activos", nargs="+", default=list(art.ACTIVOS),
                        choices=list(art.ACTIVOS))
    args = parser.parse_args()
    cargar_env(art.RAIZ / ".env")
    try:
        servicio = Servicio()
        for activo in args.activos:
            print(json.dumps(servicio.pronosticar(activo), indent=2, ensure_ascii=False))
    except (ErrorDatos, FileNotFoundError) as e:
        raise SystemExit(f"Error: {e}")


if __name__ == "__main__":
    main()
