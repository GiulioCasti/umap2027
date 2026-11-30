"""Dataset adapters. Each one is a subpackage with ``load(pipeline) -> {table: frame}``."""

from importlib import import_module
from typing import Any

import polars as pl


def load_tables(pipeline: dict[str, Any]) -> dict[str, pl.DataFrame]:
    """The common schema from the adapter named by ``pipeline["dataset"]``."""
    return import_module(f"pipeline.adapters.{pipeline['dataset']}").load(pipeline)
