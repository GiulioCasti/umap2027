"""Verification models (as ``ruolo_governa_strategia``, section 5): nothing to learn.

- :class:`RandomRanker`: a uniform random score;
- :class:`RoundSize`: the log of the round's amount (undeclared = the median of
  the rounds before 1 January of the cut's year);
- :class:`MarketPopularity`: the sum over the five attributes of the market's
  log-probability (``match_market_*``);
- :class:`NaiveBayes`: the sum over the five attributes of a source's smoothed
  log-probability (``match_<source>_*``), averaged over its sources ("person +
  fund" = 0.5 each, as in the old experiment). With no active source it falls back
  to the market.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from p1pipe.config import apply_override
from p1pipe.features.match import ATTRIBUTES, column_name, match_features
from p1pipe.histories import SOURCES
from p1pipe.models.base import SCORE_COLUMNS, ChoiceData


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


class RoundSize(_NoFit):
    name = "round size"

    def score(self, data: ChoiceData) -> pl.DataFrame:
        rounds = data.tables["rounds"]
        cy = data.events.select("event_id", pl.col("cut").dt.year().alias("_y"))
        medians = pl.DataFrame(
            [(y, rounds.filter(pl.col("date") < date(y, 1, 1))["amount"].median()) for y in cy["_y"].unique().to_list()],
            schema={"_y": pl.Int32, "_median": pl.Float64}, orient="row",
        )
        return (
            data.candidates.join(cy, on="event_id").join(medians, on="_y")
            .join(rounds.select("round_id", "amount"), on="round_id")
            .with_columns(pl.col("amount").fill_null(pl.col("_median")).log1p().alias("score"))
            .select(SCORE_COLUMNS)
        )


class NaiveBayes(_NoFit):
    """Mean over ``sources`` of the summed match columns (decay ``decay`` per year)."""

    def __init__(self, sources: tuple[str, ...], decay: float = 0.0, name: str | None = None):
        self.sources, self.decay = tuple(sources), decay
        self.name = name or "NB " + " + ".join(sources) + (f", decay {decay:g}" if decay else "")

    def score(self, data: ChoiceData) -> pl.DataFrame:
        sources = [s for s in self.sources if s in self.active_sources and s != "market"]
        p = apply_override(data.pipeline, {"features": {"match": {"sources": sources, "decays": [self.decay]}}})
        f = match_features(data.candidates.select("event_id", "round_id"), data.events, data.tables, p, data.histories, dtype=pl.Float64)
        if not sources:
            return f.select("event_id", "round_id", pl.sum_horizontal([column_name("market", a) for a in ATTRIBUTES]).alias("score"))
        per_source = [pl.sum_horizontal([column_name(s, a, self.decay) for a in ATTRIBUTES]) for s in sources]
        return f.select("event_id", "round_id", (pl.sum_horizontal(per_source) / len(sources)).alias("score"))


class MarketPopularity(NaiveBayes):
    def __init__(self):
        super().__init__(sources=(), name="market popularity")
