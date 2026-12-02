"""Verification models: nothing to learn.

- :class:`RandomRanker`: a uniform random score;
- :class:`NaiveBayes`: the sum over the attributes of a source's smoothed
  log-probability (``match_<source>_*``; for the market, the share of the value
  among the rounds of the ``market_months`` before the cut), averaged over its
  sources (four sources = 0.25 each). Only the active sources count; with none
  active it falls back to the market.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from pipeline.config import apply_override
from pipeline.features.match import attributes, column_name, match_features
from pipeline.histories import SOURCES
from pipeline.models.base import ChoiceData


class _NoFit:
    active_sources: tuple[str, ...] = SOURCES

    def fit(self, train, val, active_sources=SOURCES) -> None:
        self.active_sources = tuple(active_sources)


class RandomRanker(_NoFit):
    def __init__(self, seed: int = 0, name: str = "random"):
        self.name, self.rng = name, np.random.default_rng(seed)

    def score(self, data: ChoiceData) -> pl.DataFrame:
        c = data.candidates.sort("event_id", "round_id")
        return c.select("event_id", "round_id").with_columns(pl.Series("score", self.rng.random(c.height)))


class NaiveBayes(_NoFit):
    """Mean over ``sources`` of the summed match columns (decay ``decay`` per year;
    the market has no decay)."""

    def __init__(self, sources: tuple[str, ...], decay: float = 0.0, name: str | None = None):
        self.sources, self.decay = tuple(sources), decay
        self.name = name or "NB " + " + ".join(sources) + (f", decay {decay:g}" if decay else "")

    def score(self, data: ChoiceData) -> pl.DataFrame:
        sources = tuple(s for s in self.sources if s in self.active_sources) or ("market",)
        f = source_scores(data, sources, self.decay)
        return f.select(
            "event_id", "round_id", (pl.sum_horizontal([f"score_{s}" for s in sources]) / len(sources)).alias("score")
        )


def source_scores(data: ChoiceData, sources: tuple[str, ...], decay: float = 0.0) -> pl.DataFrame:
    """``event_id``, ``round_id`` and one ``score_<source>`` per source for ``data.candidates``: the
    sum over the attributes of the source's match columns (decay ``decay``; none for the market).

    Pass one quarter of candidates at most (:meth:`ChoiceData.batches`).
    """
    with_history = [s for s in sources if s != "market"]
    p = apply_override(data.pipeline, {"features": {"match": {"sources": with_history, "decays": [decay]}}})
    f = match_features(
        data.candidates.select("event_id", "round_id"), data.events, data.tables, p, data.histories, dtype=pl.Float64
    )
    return f.select(
        "event_id",
        "round_id",
        *[
            pl.sum_horizontal(
                [column_name(s, a, 0.0 if s == "market" else decay) for a in attributes(data.pipeline)]
            ).alias(f"score_{s}")
            for s in sources
        ],
    )
