"""Helpers for notebooks/: start in the repository root, show results."""

from __future__ import annotations

import os
from pathlib import Path


def setup() -> Path:
    """Change to the repository root (the folder with pyproject.toml), so the relative paths in
    configs/ resolve the same way as for scripts run from the root."""
    here = Path.cwd().resolve()
    for folder in (here, *here.parents):
        if (folder / "pyproject.toml").exists() and (folder / "configs").is_dir():
            os.chdir(folder)
            return folder
    raise FileNotFoundError("repository root not found above the current directory")
