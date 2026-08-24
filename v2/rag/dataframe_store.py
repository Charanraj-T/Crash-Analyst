from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import get_settings


def _path() -> Path:
    return Path(get_settings().chroma_persist_dir).parent / "ingested_data.csv"


def save(df: pd.DataFrame) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load() -> pd.DataFrame | None:
    path = _path()
    return pd.read_csv(path) if path.exists() else None


def clear() -> None:
    _path().unlink(missing_ok=True)
