"""What every model receives and implements.

A model gets :class:`ChoiceData` objects and never reads a raw table. Candidates
are built **one quarter at a time** (:meth:`ChoiceData.batches`): all the test
candidates of a window together would not fit in memory. Each event (a person in a quarter)
keeps its chosen rounds and the uniform sample of ``candidates.eval_sampler`` (all the others by
default), the same for every model. A training set can ask for the candidates of
``candidates.train_sampler`` (:meth:`ChoiceData.sampled_batches`).

Ablations are the ``active_sources`` passed to :meth:`Ranker.fit`, the same for
every model (``sources:`` in ``pipeline.yaml``). Without a source a model sees nothing that comes from it:
its history, its access count and its person cells (:data:`SOURCE_CELLS`) are not there, not 0.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

import polars as pl

from pipeline import candidates as C
from pipeline.histories import SOURCES, Histories

#: The person cells (event features) that come from each source, gone without it: the person's history size and
#: the years since their last round (from their rounds); the org's history size, size and median round amount;
#: the network's history size. ``investor_type`` and ``role_group`` say who the person is and stay in every
#: ablation; the market has no person cell (its shares are on the candidate).
SOURCE_CELLS = {
    "person": ("n_person", "years_since_last"),
    "org": ("n_org", "org_size", "org_median_round_amount"),
    "network": ("n_network",),
    "market": (),
}


def inactive_cells(active: tuple[str, ...]) -> set[str]:
    """The person cells of the sources not in ``active``."""
    return {c for s, cells in SOURCE_CELLS.items() if s not in active for c in cells}


#: The answer, or what gives it away: hidden from :meth:`Ranker.score`. ``choices`` holds the chosen rounds, their
#: dates (the rounds of the same day are a few dozen of ~3,000 candidates), the entity the person represented
#: and whether as an angel.
LABEL_COLUMNS = {"events": ["choices"], "candidates": ["is_chosen"]}


class ChoiceData:
    """A set of events with what a model may look at.

    :param events: Rows of :func:`pipeline.events.build_events`.
    :param tables: The common schema (a graph model can read it directly).
    :param pipeline: The configuration.
    :param histories: :class:`Histories` built on a superset of ``events``.
    :param person_features: Output of :func:`pipeline.person_features.build_person_features`
        for a superset of ``events``.
    :param candidates: The candidates, if already built (else built on demand).
    """

    def __init__(
        self,
        events: pl.DataFrame,
        tables: dict[str, pl.DataFrame],
        pipeline: dict[str, Any],
        histories: Histories,
        person_features: pl.DataFrame,
        candidates: pl.DataFrame | None = None,
    ):
        self.events = events
        self.tables = tables
        self.pipeline = pipeline
        self.histories = histories
        ids = events["event_id"].implode()
        self.person_features = person_features.filter(pl.col("event_id").is_in(ids))
        self._candidates = None if candidates is None else candidates.filter(pl.col("event_id").is_in(ids))

    @property
    def candidates(self) -> pl.DataFrame:
        """``event_id``, ``round_id``, ``is_chosen`` (all quarters: large for test sets)."""
        if self._candidates is None:
            self._candidates = pl.concat([b.candidates for b in self.batches()])
        return self._candidates

    def subset(self, events: pl.DataFrame, candidates: pl.DataFrame | None = None) -> ChoiceData:
        cands = candidates if candidates is not None else self._candidates
        return ChoiceData(events, self.tables, self.pipeline, self.histories, self.person_features, cands)

    def batches(self) -> Iterator[ChoiceData]:
        """One :class:`ChoiceData` per quarter, with its candidates."""
        yield from self._quarters(C.sample_eval)

    def _quarters(self, sample) -> Iterator[ChoiceData]:
        """One :class:`ChoiceData` per quarter, its candidates drawn by ``sample`` from all of the quarter's
        (or from the candidates already held)."""
        if self._candidates is not None:
            for _, ev in self.events.group_by("quarter", maintain_order=True):
                held = self._candidates.filter(pl.col("event_id").is_in(ev["event_id"].implode()))
                # a scoring view has no labels: its candidates were sampled already
                yield self.subset(ev, sample(held, self.pipeline) if "is_chosen" in held.columns else held)
            return
        pool = C.candidate_pool(self.tables, self.pipeline)
        for quarter in sorted(self.events["quarter"].unique()):
            ev = self.events.filter(pl.col("quarter") == quarter)
            yield self.subset(ev, sample(C.build_candidates(ev, self.tables, self.pipeline, pool), self.pipeline))

    def for_scoring(self) -> ChoiceData:
        """The same data without the answer (:data:`LABEL_COLUMNS`): what :meth:`Ranker.score` receives.

        ``tables`` stay whole (a graph model reads them): a model that reads them
        directly must keep to ``date < cut`` itself.
        """
        view = ChoiceData(
            self.events.drop(LABEL_COLUMNS["events"]),
            self.tables,
            self.pipeline,
            self.histories,
            self.person_features,
            self.candidates.drop(LABEL_COLUMNS["candidates"]),
        )
        return view

    def sampled_batches(self) -> Iterator[ChoiceData]:
        """One :class:`ChoiceData` per quarter with the candidates of ``candidates.train_sampler``, drawn from
        all of the quarter's candidates (not from the evaluation sample): what a model trains on."""
        yield from self._quarters(C.sample_train)


@runtime_checkable
class Ranker(Protocol):
    """A model that orders the candidates of each event."""

    name: str

    def fit(self, train: ChoiceData, val: ChoiceData | None, active_sources: tuple[str, ...] = SOURCES) -> None: ...

    def score(self, data: ChoiceData) -> pl.DataFrame:
        """Columns ``event_id``, ``round_id``, ``score`` (higher = more likely), one row per candidate of ``data``."""
        ...


@runtime_checkable
class SourceWeighted(Ranker, Protocol):
    def source_weights(self, data: ChoiceData) -> pl.DataFrame:
        """Columns ``event_id``, ``person_id`` and one weight per active source."""
        ...
