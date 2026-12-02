"""The reference model: :class:`RandomRanker`, a uniform random score (the floor of every metric)."""

from __future__ import annotations

import numpy as np
import polars as pl

from pipeline.histories import SOURCES
from pipeline.models.base import ChoiceData


class RandomRanker:
    """A uniform random score; ``fit`` only records the active sources."""

    active_sources: tuple[str, ...] = SOURCES

    def __init__(self, seed: int = 0, name: str = "random"):
        self.name, self.rng = name, np.random.default_rng(seed)

    def fit(self, train, val, active_sources=SOURCES) -> None:
        self.active_sources = tuple(active_sources)

    def score(self, data: ChoiceData) -> pl.DataFrame:
        c = data.candidates.sort("event_id", "round_id")
        return c.select("event_id", "round_id").with_columns(pl.Series("score", self.rng.random(c.height)))
