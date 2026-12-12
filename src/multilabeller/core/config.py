"""Configuration loading.

The bundled ``config.yml`` (next to this package) is read first; a user file
given with ``--config`` or ``$MULTILABELLER_CONFIG`` is merged on top of it.
Relative paths in a file are resolved against that file's folder, not the
current working directory.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_FILE = PACKAGE_DIR / "config.yml"

DEFAULTS = {
    "output_path": "output",
    "SAM": {"device": "cpu", "model": "vit_b", "checkpoint": None},
    "gui": {
        "contour_thickness": 2,
        "max_vertex_handles": 500,
        "wheel_circle_radius": 10,
    },
    "detectors": {
        "simplify_tolerance": 1.0,
        "plugins": [],
        "threshold": {"min_area": 20, "invert": "auto"},
    },
    "shortcuts": {
        "circle_mode": "b",
        "wheel_circle_mode": "w",
        "ellipse_mode": "e",
        "drawed_contour_mode": "c",
        "selection_mode": "v",
        "contour_visibility_mode": "m",
        "save_contour": "Space",
        "delete_contour": "Backspace",
        "apply_SAM": "s",
        "simplify_contour": "x",
        "convert_to_polygon": "p",
        "next_image": "PgDown",
        "previous_image": "PgUp",
        "fit_view": "f",
    },
}

_PATH_KEYS = [("output_path",), ("SAM", "checkpoint")]

# Tk key names used by the legacy config -> Qt key names
_TK_TO_QT = {" ": "Space", "BackSpace": "Backspace", "Return": "Return", "Prior": "PgUp", "Next": "PgDown"}


def tk_to_qt_key(key: str) -> str:
    key = str(key)
    if key in _TK_TO_QT:
        return _TK_TO_QT[key]
    if key.startswith("<") and key.endswith(">"):
        key = key[1:-1]
    return _TK_TO_QT.get(key, key)


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _read(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    base = path.resolve().parent
    for keys in _PATH_KEYS:
        node = data
        for k in keys[:-1]:
            node = node.get(k) if isinstance(node, dict) else None
        if isinstance(node, dict) and node.get(keys[-1]):
            p = Path(node[keys[-1]]).expanduser()
            node[keys[-1]] = str(p if p.is_absolute() else base / p)
    plugins = (data.get("detectors") or {}).get("plugins") or []
    data.setdefault("detectors", {})["plugins"] = [
        str(base / p) if str(p).endswith(".py") and not Path(p).is_absolute() else p
        for p in plugins
    ]
    return data


def load_config(user_file=None) -> dict:
    config = _merge(DEFAULTS, {})
    if DEFAULT_CONFIG_FILE.is_file():
        config = _merge(config, _read(DEFAULT_CONFIG_FILE))
    user_file = user_file or os.environ.get("MULTILABELLER_CONFIG")
    if user_file:
        config = _merge(config, _read(Path(user_file)))
    if not Path(config["output_path"]).is_absolute():
        config["output_path"] = str(PACKAGE_DIR / config["output_path"])
    config["shortcuts"] = {k: tk_to_qt_key(v) for k, v in config["shortcuts"].items()}
    return config
