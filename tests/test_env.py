"""Phase 1 smoke tests verifying project structure and Python dependencies."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_python_version_and_venv() -> None:
    """Ensure Python >= 3.12 is running inside the virtual environment."""
    assert sys.version_info >= (3, 12)
    assert sys.prefix != sys.base_prefix


def test_required_packages_importable() -> None:
    """Ensure core Phase 1 ML and testing packages are importable."""
    for module_name in ("numpy", "pandas", "sklearn", "joblib", "matplotlib", "pytest"):
        mod = importlib.import_module(module_name)
        assert mod is not None


def test_baseline_project_files_exist() -> None:
    """Ensure required Phase 1 documentation and config files exist."""
    for filename in ("README.md", "PROJECT_CONTEXT.md", "requirements.txt", ".gitignore", ".env.example"):
        assert (PROJECT_ROOT / filename).is_file(), f"Missing {filename}"

