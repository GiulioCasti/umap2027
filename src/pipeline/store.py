"""The processed data on disk: the common schema, the events and the person features.

:func:`load_common` builds them once (steps 1, 2 and 5) and saves them as parquet under
``data/processed/<key>/`` (gitignored like the raw data: never versioned or shared); later calls read
them back. ``<key>`` is a hash of everything they depend on: the configuration sections
:data:`KEY_SECTIONS`, ``config/rules.yaml`` and the code of :data:`KEY_CODE`. Changing any of them
gives a new folder, so a saved copy is never stale. Candidates, histories and match features stay
on demand: rebuilt in seconds, and far larger (thousands of candidates x tens of columns per event).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from pipeline import schema
from pipeline.adapters import load_tables
from pipeline.config import PROJECT_ROOT
from pipeline.events import build_events
from pipeline.person_features import build_person_features

#: Where the processed data go (inside ``data/``, which git ignores).
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
#: The configuration sections the saved tables depend on.
KEY_SECTIONS = ("dataset", "data_dir", "pitchbook", "dates", "windows", "events", "histories", "person_features")
#: The code that builds them (files or folders under ``src/pipeline/``).
KEY_CODE = ("adapters", "common", "config.py", "schema.py", "events.py", "histories.py", "person_features.py")
_SRC = Path(__file__).resolve().parent


def key(pipeline: dict[str, Any]) -> str:
    """The folder name of the processed data of ``pipeline``: 12 hex digits."""
    h = hashlib.sha256(json.dumps({k: pipeline.get(k) for k in KEY_SECTIONS}, sort_keys=True, default=str).encode())
    h.update((PROJECT_ROOT / "config" / "rules.yaml").read_bytes())
    for entry in KEY_CODE:
        path = _SRC / entry
        for f in sorted(path.rglob("*.py")) if path.is_dir() else [path]:
            h.update(str(f.relative_to(_SRC)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:12]


def load_common(
    pipeline: dict[str, Any], root: Path = PROCESSED_DIR
) -> tuple[dict[str, pl.DataFrame], pl.DataFrame, pl.DataFrame]:
    """``tables`` (the common schema, plus the adapter's diagnostic frames prefixed ``_``),
    ``events`` and ``person_features``: read from ``root/<key>/``, or built and saved there.

    The folder also holds ``config.yaml``, the configuration sections they were built with.
    """
    folder = Path(root) / key(pipeline)
    if not folder.exists():
        tables = load_tables(pipeline)
        common = {n: t for n, t in tables.items() if n in schema.SCHEMA}
        events = build_events(common, pipeline)
        frames = {
            **{f"tables/{n}": t for n, t in tables.items()},
            "events": events,
            "person_features": build_person_features(events, common, pipeline),
        }
        tmp = folder.with_name(folder.name + ".tmp")  # written aside, renamed when complete
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "tables").mkdir(parents=True)
        for name, frame in frames.items():
            frame.write_parquet(tmp / f"{name}.parquet")
        (tmp / "config.yaml").write_text(
            yaml.safe_dump({k: pipeline.get(k) for k in KEY_SECTIONS}, allow_unicode=True, sort_keys=False)
        )
        tmp.rename(folder)
    tables = {f.stem: pl.read_parquet(f) for f in sorted((folder / "tables").glob("*.parquet"))}
    return tables, pl.read_parquet(folder / "events.parquet"), pl.read_parquet(folder / "person_features.parquet")
