"""One copy of a model for the angels and one for the others.

An angel is a person without an org at the cut (``investor_type`` "Angel (individual)" in the person's
features; never read from the chosen rounds). Angels have no fund: in a single model their choices
shape the parameters shared with everyone (in the AttentionMoE, the experts' weights, mostly the person's), so
for a VC the person expert may describe how an angel chooses. Here each group has its own copy, fitted
on its own training events; the angels' copy runs without the ``org`` source (always empty for them).
Every event is scored, weighted and explained by the copy of its group.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import polars as pl

from pipeline.histories import SOURCES
from pipeline.models.base import ChoiceData

ANGEL = "Angel (individual)"


class SplitByAngel:
    def __init__(self, factory: Callable[[], Any], name: str | None = None):
        self.factory = factory
        self.name = name or f"{factory().name} split"
        self.models: dict[bool, Any] = {}
        self.n_train: dict[bool, int] = {}

    @staticmethod
    def _part(data: ChoiceData, is_angel: bool) -> ChoiceData:
        angels = data.person_features.filter(pl.col("investor_type") == ANGEL)["event_id"].implode()
        return data.subset(data.events.filter(pl.col("event_id").is_in(angels) == is_angel))

    def fit(self, train: ChoiceData, val: ChoiceData | None, active_sources: tuple[str, ...] = SOURCES) -> None:
        self.models, self.n_train = {}, {}
        for is_angel in (True, False):
            part = self._part(train, is_angel)
            self.n_train[is_angel] = part.events.height
            if not part.events.height:
                continue
            active = tuple(s for s in active_sources if not (is_angel and s == "org"))
            model = self.factory()
            model.fit(part, None if val is None else self._part(val, is_angel), active)
            self.models[is_angel] = model

    def _each(self, data: ChoiceData, method: str) -> pl.DataFrame:
        parts = []
        for is_angel in (True, False):
            part = self._part(data, is_angel)
            if not part.events.height:
                continue
            if is_angel not in self.models:
                raise ValueError(f"SplitByAngel: no {'angel' if is_angel else 'non-angel'} training events")
            parts.append(getattr(self.models[is_angel], method)(part))
        return pl.concat(parts)

    def score(self, data: ChoiceData) -> pl.DataFrame:
        return self._each(data, "score")

    def source_weights(self, data: ChoiceData) -> pl.DataFrame:
        return self._each(data, "source_weights").sort("event_id")

    def responsibilities(self, data: ChoiceData) -> pl.DataFrame:
        return self._each(data, "responsibilities").sort("event_id")
