from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
import traceback
from pathlib import Path

from .base import Detector
from .sam import SamDetector
from .threshold import ThresholdDetector

ENTRY_POINT_GROUP = "multilabeller.detectors"
BUILTIN = [ThresholdDetector, SamDetector]


def _entry_point_classes():
    from importlib import metadata

    eps = metadata.entry_points()
    if hasattr(eps, "select"):
        selected = eps.select(group=ENTRY_POINT_GROUP)
    else:  # Python 3.9
        selected = eps.get(ENTRY_POINT_GROUP, [])
    for ep in selected:
        yield f"entry point '{ep.name}'", ep.load


def _module_classes(spec: str):
    if spec.endswith(".py"):
        path = Path(spec)
        name = f"multilabeller_plugin_{path.stem}"
        module_spec = importlib.util.spec_from_file_location(name, path)
        if module_spec is None:
            raise ImportError(f"Cannot load {path}")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(spec)
    return [
        obj
        for obj in vars(module).values()
        if inspect.isclass(obj)
        and issubclass(obj, Detector)
        and obj is not Detector
        and obj.__module__ == module.__name__
    ]


def discover(config: dict) -> tuple[list[Detector], list[str]]:
    """Instantiate every detector. Returns (detectors, error messages).
    A broken plugin produces an error message, never an exception."""
    classes: list[type] = list(BUILTIN)
    errors: list[str] = []

    for spec in config.get("detectors", {}).get("plugins", []) or []:
        try:
            classes.extend(_module_classes(str(spec)))
        except Exception:
            errors.append(f"Plugin {spec}: {traceback.format_exc(limit=3)}")

    try:
        for label, load in _entry_point_classes():
            try:
                obj = load()
                classes.extend(obj if isinstance(obj, (list, tuple)) else [obj])
            except Exception:
                errors.append(f"{label}: {traceback.format_exc(limit=3)}")
    except Exception:
        errors.append(f"Entry points: {traceback.format_exc(limit=3)}")

    detectors, names = [], set()
    for cls in classes:
        try:
            det = cls(config)
        except Exception:
            errors.append(f"{cls}: {traceback.format_exc(limit=3)}")
            continue
        if det.name in names:
            errors.append(f"Duplicate detector name '{det.name}' ignored")
            continue
        names.add(det.name)
        detectors.append(det)
    return detectors, errors
