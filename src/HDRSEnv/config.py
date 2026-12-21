"""Shared configuration loading for TTAEnvironment experiments."""

import json
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _SRC_DIR.parent
_CONFIGS_DIR = _REPO_ROOT / "configs"


def load_config(name: str) -> dict:
    """
    Load a named environment configuration from ``configs/<name>.json``.

    Documentation-only keys (prefixed with ``_``) are stripped. The
    ``plant_config_file`` path (e.g. ``HDRSEnv/data/plant_setup.json``) is
    resolved to an absolute path relative to the ``src/`` directory so the
    config can be used from any working directory.

    Parameters
    ----------
    name : str
        Configuration name, e.g. ``'low'``, ``'medium'``, ``'high'``.

    Returns
    -------
    dict
        Configuration dict ready to pass to ``TTAEnvironment``.
    """
    path = _CONFIGS_DIR / f"{name}.json"
    with open(path) as f:
        cfg = json.load(f)
    for k in [k for k in cfg if k.startswith("_")]:
        del cfg[k]
    cfg["plant_config_file"] = str(_SRC_DIR / cfg["plant_config_file"])
    return cfg
