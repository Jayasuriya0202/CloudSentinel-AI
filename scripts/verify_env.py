"""Phase 1 environment verification script for CloudSentinel AI."""

from __future__ import annotations

import importlib
import importlib.metadata
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_PACKAGES = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("sklearn", "scikit-learn"),
    ("joblib", "joblib"),
    ("matplotlib", "matplotlib"),
    ("pytest", "pytest"),
]

REQUIRED_DIRECTORIES = [
    "src/cloudsentinel",
    "src/cloudsentinel/config",
    "src/cloudsentinel/ingestion",
    "src/cloudsentinel/features",
    "src/cloudsentinel/models",
    "src/cloudsentinel/alerting",
    "api",
    "frontend",
    "infra/terraform",
    "infra/lambda",
    "data/raw",
    "data/processed",
    "artifacts/models",
    "scripts",
    "tests",
    ".github/workflows",
    ".git",
]

REQUIRED_FILES = [
    "README.md",
    "PROJECT_CONTEXT.md",
    "requirements.txt",
    ".gitignore",
    ".env.example",
]


def verify_python() -> bool:
    """Verify Python version and virtual environment execution."""
    version_str = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    in_venv = sys.prefix != sys.base_prefix
    print(f"[INFO] Python executable : {sys.executable}")
    print(f"[INFO] Python version    : {version_str}")
    print(f"[INFO] Inside venv       : {in_venv}")
    if sys.version_info < (3, 12):
        print("[FAIL] Python >= 3.12 is required.")
        return False
    if not in_venv:
        print("[FAIL] Script is not running inside a Python virtual environment.")
        return False
    print("[PASS] Python runtime check")
    return True


def verify_packages() -> bool:
    """Verify required Python packages can be imported and report versions."""
    all_ok = True
    for import_name, dist_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(import_name)
            pkg_version = importlib.metadata.version(dist_name)
            print(f"[PASS] {dist_name} ({pkg_version})")
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {dist_name}: {exc}")
            all_ok = False

    try:
        from sklearn.ensemble import IsolationForest  # noqa: F401

        print("[PASS] sklearn.ensemble.IsolationForest importable")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] IsolationForest import failed: {exc}")
        all_ok = False

    return all_ok


def verify_structure() -> bool:
    """Verify modular directory layout and baseline root files."""
    all_ok = True
    for rel_dir in REQUIRED_DIRECTORIES:
        path = PROJECT_ROOT / rel_dir
        if not path.is_dir():
            print(f"[FAIL] Missing directory: {rel_dir}")
            all_ok = False
    for rel_file in REQUIRED_FILES:
        path = PROJECT_ROOT / rel_file
        if not path.is_file():
            print(f"[FAIL] Missing file: {rel_file}")
            all_ok = False

    if all_ok:
        print(
            f"[PASS] Directory structure ({len(REQUIRED_DIRECTORIES)} dirs) "
            f"and root files ({len(REQUIRED_FILES)} files)"
        )
    return all_ok


def main() -> int:
    print("=== CloudSentinel AI — Phase 1 Environment Verification ===")
    checks = [
        verify_python(),
        verify_packages(),
        verify_structure(),
    ]
    if all(checks):
        print("=== RESULT: ALL CHECKS PASSED ===")
        return 0
    print("=== RESULT: VERIFICATION FAILED ===")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

