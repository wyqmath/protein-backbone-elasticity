"""Reference data discovery; importing never creates files or downloads data."""
import os
from pathlib import Path


def cache_directory():
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "protein-backbone-elasticity" / "references"


def data_directory():
    configured = os.environ.get("BACKBONE_ELASTICITY_REFERENCE_DATA")
    return Path(configured).expanduser() if configured else cache_directory() / "data"


def reference_file(name):
    path = data_directory() / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing reference parameters: {path}. Run scripts/fetch_reference_data.py "
            "or pass an explicit parameter path to load_published().")
    return path
