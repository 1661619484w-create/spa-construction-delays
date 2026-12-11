"""Служебное: хеш данных, версии библиотек (для журнала экспериментов и воспроизводимости)."""
from __future__ import annotations

import hashlib
import platform
from importlib import metadata
from pathlib import Path

PACKAGES = ["numpy", "pandas", "scikit-learn", "catboost", "lightgbm", "optuna", "dowhy", "econml",
            "causal-learn", "shap", "streamlit"]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions() -> dict:
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out
