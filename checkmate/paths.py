"""Project-relative paths.

Every file location is resolved from the project folder, never from the
current working directory. Scripts therefore behave the same whether they are
started from a launcher, a terminal in another folder, or an IDE.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config" / "settings.json"
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = DATA_DIR / "logs"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
TESTS_DIR = PROJECT_ROOT / "tests"


def resolve(path_text: str | Path) -> Path:
    """Return an absolute path; relative paths are taken from the project root."""
    path = Path(path_text)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def ensure_data_dirs() -> None:
    for folder in (DATA_DIR, LOG_DIR, SNAPSHOT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
