"""Shared configuration loading for TTAEnvironment experiments."""

import argparse
import json
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _SRC_DIR.parent
_CONFIGS_DIR = _REPO_ROOT / "configs"


def config_names() -> list[str]:
    """Return the names of the bundled scenarios in ``configs/``."""
    return sorted(p.stem for p in _CONFIGS_DIR.glob("*.json"))


def scenario_arg(value: str) -> str:
    """argparse type: a bundled scenario name or the path to a scenario ``.json`` file."""
    if value in config_names() or (value.endswith(".json") and Path(value).is_file()):
        return value
    raise argparse.ArgumentTypeError(
        f"{value!r} is neither a scenario file nor one of: {', '.join(config_names())}"
    )


def load_config(name: str | Path) -> dict:
    """
    Load an environment configuration by name or from a JSON file.

    A bare name such as ``'smartphone_medium_load'`` loads the bundled
    ``configs/<name>.json``; its ``plant_config_file`` (e.g.
    ``HDRSEnv/data/plant_setup.json``) is resolved relative to the ``src/``
    directory. A path to a ``.json`` file loads a user-defined scenario; its
    ``plant_config_file`` is resolved relative to the scenario file's own
    directory, so a scenario and its plant can be kept side by side.

    Documentation-only keys (prefixed with ``_``) are stripped. The plant
    path is made absolute so the config can be used from any working
    directory.

    Parameters
    ----------
    name : str or Path
        Bundled configuration name, or path to a scenario ``.json`` file.

    Returns
    -------
    dict
        Configuration dict ready to pass to ``TTAEnvironment``.
    """
    if str(name).endswith(".json"):
        path = Path(name).resolve()
        plant_base = path.parent
    else:
        path = _CONFIGS_DIR / f"{name}.json"
        plant_base = _SRC_DIR
    with open(path) as f:
        cfg = json.load(f)
    for k in [k for k in cfg if k.startswith("_")]:
        del cfg[k]
    cfg["plant_config_file"] = str(plant_base / cfg["plant_config_file"])
    return cfg
