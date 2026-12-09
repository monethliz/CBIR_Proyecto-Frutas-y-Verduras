"""Utilidades de rutas portables (compatible con código fuente y ejecutable PyInstaller)."""

from __future__ import annotations

import sys
from pathlib import Path


def get_app_dir() -> Path:
    """Devuelve la carpeta base de la aplicación tanto en Python como en .exe empaquetado."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resolve_asset_path(raw_path: str | Path, base_dir: Path | None = None) -> Path:
    """Resuelve rutas absolutas o relativas respecto a la carpeta de la aplicación."""
    p = Path(raw_path)
    try:
        if p.is_file():
            return p
    except OSError:
        pass
    root = base_dir or get_app_dir()
    candidate = root / p
    try:
        if candidate.is_file():
            return candidate
    except OSError:
        pass
    cwd_candidate = Path.cwd() / p
    try:
        if cwd_candidate.is_file():
            return cwd_candidate
    except OSError:
        pass
    return p
