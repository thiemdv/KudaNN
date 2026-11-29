"""Zero-collision backend discovery registry for all KudaNN implementations.

Each backend implements a `knn.py` module inside its own folder and registers its
BaseKNN subclass via `register_backend(name, cls)` (or exposes `KNN_CLASS`).
This allows adding new distance metrics or optimization variants without editing shared code.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Type

from .interface import BaseKNN

_BACKENDS: dict[str, Type[BaseKNN]] = {}


def register_backend(name: str, cls: Type[BaseKNN]) -> None:
    """Register a BaseKNN implementation under a unique name."""
    if not issubclass(cls, BaseKNN):
        raise TypeError(f"Backend '{name}' must subclass BaseKNN, got {cls}")
    _BACKENDS[name] = cls


def get_backend(name: str) -> Type[BaseKNN]:
    """Return a registered backend class by name (triggering discovery if needed)."""
    if name not in _BACKENDS:
        discover_backends()
    if name not in _BACKENDS:
        available = ", ".join(sorted(_BACKENDS)) or "<none>"
        raise KeyError(f"Unknown KNN backend '{name}'. Available: {available}")
    return _BACKENDS[name]


def list_backends() -> list[str]:
    """Discover and return sorted names of all registered backends."""
    discover_backends()
    return sorted(_BACKENDS)


def _try_import_lane(module_path: str, fallback_name: str) -> None:
    try:
        mod = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        # Ignore missing unimplemented lane modules; surface broken internal imports.
        if exc.name == module_path or module_path.startswith(f"{exc.name}."):
            return
        raise
    knn_cls = getattr(mod, "KNN_CLASS", None)
    if knn_cls is not None and issubclass(knn_cls, BaseKNN):
        name = getattr(knn_cls, "backend_name", fallback_name)
        if name not in _BACKENDS:
            register_backend(name, knn_cls)


def discover_backends() -> dict[str, Type[BaseKNN]]:
    """Auto-discover baseline (`src/cpu`, `src/cuda_baseline`) and optimization (`src/cuda_opt/*`) lanes."""
    src_root = Path(__file__).resolve().parent.parent

    if (src_root / "cpu" / "knn.py").exists():
        _try_import_lane("src.cpu.knn", "cpu")

    if (src_root / "cuda_baseline" / "knn.py").exists():
        _try_import_lane("src.cuda_baseline.knn", "cuda_baseline")

    opt_dir = src_root / "cuda_opt"
    if opt_dir.is_dir():
        for variant_dir in sorted(opt_dir.iterdir()):
            if variant_dir.is_dir() and (variant_dir / "knn.py").exists():
                _try_import_lane(
                    f"src.cuda_opt.{variant_dir.name}.knn",
                    f"cuda_opt_{variant_dir.name}",
                )

    return dict(_BACKENDS)
