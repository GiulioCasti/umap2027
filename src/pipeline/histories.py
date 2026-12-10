"""Step 4: the past rounds of each source, cut at the event.

For an event (person, ``cut``) the four sources are:

- **person**: the person's rounds;
- **org**: the rounds of the person's org at the cut (:func:`represented_org`, never read from the
  chosen rounds), without the person's own rounds (``org_includes_person: true`` keeps them);
- **network**: the rounds of the person's usual co-investors (at least
  ``min_shared_rounds`` of the person's rounds in common in the ``window_years``
  before the cut), without the person's own rounds. The co-investors are the other
  investors in the person's rounds, never the entity the person represented there or
  the person's org at the cut (not the other people of those rounds: PitchBook knows the
  referent for only ~38% of participations);
- **market**: every round in the ``market_months`` before the cut.

:meth:`Histories.coinvestors` gives the person's usual co-investors, :meth:`Histories.org_coinvestors` those of
the org at the cut (the same rule on the org's rounds): :mod:`pipeline.features.candidate` counts how many of
them already invested in a candidate's company.

Every round of a history has a date strictly before ``cut`` and a role
(``is_lead``; null for the market, where there is no one to be lead). The person,
org and network histories keep only the rounds of the ``years`` years before the cut
(null = all the past) and, with ``max_len``, only the ``max_len[source]`` most recent.
By default ``years`` = ``histories.history_years`` and no ``max_len``; what every
model reads is ``features.history`` (:func:`pipeline.evaluation.build_choice_data`).

Histories are not a stored table: materialising them for every event would
multiply millions of rows (the market alone is ~13,000 rounds per event).
:class:`Histories` answers them on demand, for one event or for a batch.
"""

from __future__ import annotations

from typing import Any

import polars as pl

SOURCES = ("person", "org", "network", "market")
#: How the person's org at the cut is read (``histories.org_at_t``).
ORG_RULES = ("last_round", "affiliation")
HISTORY_COLUMNS = ["event_id", "round_id", "date", "is_lead"]
BATCH = 5000  # events per call when going through all of them: the network of all events at once does not fit in RAM


class Histories:
    """The histories of the four sources for a set of events.

    :param events: Output of :func:`pipeline.events.build_events` (any subset).
    :param tables: The common schema.
    :param pipeline: The configuration; ``histories:`` is read.
    :param read: ``years`` and ``max_len`` (``features.history``): how much of the person, org and network
        histories to keep; default ``histories.history_years`` years, no cap.
    """

    def __init__(
        self,
        events: pl.DataFrame,
        tables: dict[str, pl.DataFrame],
        pipeline: dict[str, Any],
        read: dict[str, Any] | None = None,
    ):
        opts = pipeline["histories"]
        if opts["org_at_t"] not in ORG_RULES:
            raise ValueError(f"histories.org_at_t must be one of {ORG_RULES}")
        self.opts = opts
        read = read or {"years": opts["history_years"], "max_len": None}
        self.years, self.max_len = read["years"], read["max_len"]
        self.person_rounds = tables["person_rounds"].select("person_id", "round_id", "date", "is_lead", "entity_id")
        self.org_rounds = tables["org_rounds"].select("org_id", "round_id", "date", "is_lead")
        self.rounds = tables["rounds"].select("round_id", "date").sort("date")
        self.events = events.select("event_id", "person_id", "cut").with_columns(
            represented_org(events, tables, pipeline).alias("org_at_t")
        )

    # ------------------------------------------------------------------ public

    def get(self, source: str, event_id: str) -> pl.DataFrame:
        """The history of one source for one event: ``round_id``, ``date``, ``is_lead``."""
        return self.frame(source, self.events.filter(pl.col("event_id") == event_id)["event_id"]).drop("event_id")

    def frame(self, source: str, event_ids: pl.Series | list[str]) -> pl.DataFrame:
        """The histories of one source for a batch of events, one row per (event, round).

        Keep the batch small for ``market`` (one quarter of events at most): every
        event carries ~13,000 market rounds.
        """
        ev = self.events.filter(pl.col("event_id").is_in(pl.Series(event_ids).implode()))
        builder = {"person": self._person, "org": self._org, "network": self._network, "market": self._market}
        if source not in builder:
            raise ValueError(f"source must be one of {SOURCES}")
        out = builder[source](ev)
        if source != "market":
            out = self._recent(out, source)
        return self._not_late(out.select(HISTORY_COLUMNS), ev, source).sort("event_id", "date", "round_id")

    @staticmethod
    def _not_late(out: pl.DataFrame, ev: pl.DataFrame, source: str) -> pl.DataFrame:
        late = out.join(ev.select("event_id", "cut"), on="event_id").filter(pl.col("date") >= pl.col("cut")).height
        if late:
            raise ValueError(f"{source}: {late} history rounds not before the cut")
        return out

    def batches(self, source: str, event_ids: pl.Series | None = None):
        """:meth:`frame` for ``event_ids`` (default: all events), :data:`BATCH` events at a time."""
        ids = self.events["event_id"] if event_ids is None else pl.Series(event_ids)
        for i in range(0, len(ids), BATCH):
            yield self.frame(source, ids[i : i + BATCH])

    def sizes(self, event_ids: pl.Series | None = None) -> pl.DataFrame:
        """Per event (default: all), how many rounds each source holds (market counted without materialising)."""
        ev = (
            self.events
            if event_ids is None
            else self.events.filter(pl.col("event_id").is_in(pl.Series(event_ids).implode()))
        )
        out = ev.select("event_id")
        for source in ("person", "org", "network"):
            n = pl.concat(
                [f.group_by("event_id").len(name=f"n_{source}") for f in self.batches(source, ev["event_id"])]
            )
            out = out.join(n, on="event_id", how="left")
        dates = self.rounds["date"]
        cut = ev["cut"]
        start = ev.select(pl.col("cut").dt.offset_by(f"-{self.opts['market_months']}mo"))["cut"]
        n_market = dates.search_sorted(cut, side="left") - dates.search_sorted(start, side="left")
        return out.with_columns(pl.Series("n_market", n_market, dtype=pl.UInt32)).with_columns(
            pl.col("^n_.*$").fill_null(0)
        )

    # ------------------------------------------------------------------ sources

    def _recent(self, rows: pl.DataFrame, source: str) -> pl.DataFrame:
        """Only the rounds of the ``years`` years before the cut (all with null), at most the ``max_len[source]``
        most recent (ties: the larger round id first)."""
        if self.years is not None:
            rows = rows.filter(pl.col("date") >= pl.col("cut").dt.offset_by(f"-{int(self.years)}y"))
        if self.max_len:
            rows = (
                rows.sort(["event_id", "date", "round_id"], descending=[False, True, True])
                .group_by("event_id", maintain_order=True)
                .head(self.max_len[source])
            )
        return rows

    def _person(self, ev: pl.DataFrame) -> pl.DataFrame:
        return ev.join(self.person_rounds, on="person_id").filter(pl.col("date") < pl.col("cut"))

    def _own_rounds(self, ev: pl.DataFrame) -> pl.DataFrame:
        """(event_id, round_id) of every round of the event's person, whatever the date."""
        return ev.select("event_id", "person_id").join(
            self.person_rounds.select("person_id", "round_id"), on="person_id"
        )

    def _org(self, ev: pl.DataFrame) -> pl.DataFrame:
        rows = (
            ev.drop_nulls("org_at_t")
            .join(self.org_rounds, left_on="org_at_t", right_on="org_id")
            .filter(pl.col("date") < pl.col("cut"))
        )
        if not self.opts["org_includes_person"]:
            rows = rows.join(self._own_rounds(ev), on=["event_id", "round_id"], how="anti")
        return rows

    def coinvestors(self, event_ids: pl.Series | list[str]) -> pl.DataFrame:
        """``event_id``, ``org_id``: the usual co-investors of each event's person (the orgs of the network)."""
        ev = self.events.filter(pl.col("event_id").is_in(pl.Series(event_ids).implode()))
        return self._coinvestors(ev).select("event_id", pl.col("other_id").alias("org_id"))

    def org_coinvestors(self, event_ids: pl.Series | list[str]) -> pl.DataFrame:
        """``event_id``, ``org_id``: the usual co-investors of each event's org at the cut, by the network's rule
        applied to the org's rounds (at least ``min_shared_rounds`` in common in the ``window_years`` before the
        cut), never the org itself; none without an org at the cut."""
        ev = self.events.filter(pl.col("event_id").is_in(pl.Series(event_ids).implode())).drop_nulls("org_at_t")
        shared = ev.join(self.org_rounds, left_on="org_at_t", right_on="org_id")
        usual = self._usual(shared, pl.col("other_id") != pl.col("org_at_t"))
        return usual.select("event_id", pl.col("other_id").alias("org_id"))

    def _coinvestors(self, ev: pl.DataFrame) -> pl.DataFrame:
        """``event_id``, ``other_id``, ``cut``: the orgs with at least ``min_shared_rounds`` of the person's rounds
        in the ``window_years`` before the cut."""
        shared = ev.join(self.person_rounds.rename({"entity_id": "_round_entity"}), on="person_id")
        # never the investor the person acts for: in that round, or the person's org at the cut
        not_self = pl.col("other_id").ne_missing(pl.col("_round_entity")) & pl.col("other_id").ne_missing(
            pl.col("org_at_t")
        )
        return self._usual(shared, not_self)

    def _usual(self, shared: pl.DataFrame, not_self: pl.Expr) -> pl.DataFrame:
        """``event_id``, ``other_id``, ``cut``: the other investors (``org_rounds``, where ``not_self``) of at least
        ``min_shared_rounds`` of the rounds ``shared`` (``event_id``, ``cut``, ``round_id``, ``date``) dated in the
        ``window_years`` before the cut."""
        net = self.opts["network"]
        others = self.org_rounds.select("round_id", pl.col("org_id").alias("other_id"))
        return (
            shared.filter(
                pl.col("date") < pl.col("cut"), pl.col("date") >= pl.col("cut").dt.offset_by(f"-{net['window_years']}y")
            )
            .join(others, on="round_id")
            .filter(not_self)
            .group_by("event_id", "other_id", "cut")
            .agg(pl.col("round_id").n_unique().alias("shared"))
            .filter(pl.col("shared") >= net["min_shared_rounds"])
        )

    def _network(self, ev: pl.DataFrame) -> pl.DataFrame:
        rounds_of = self.org_rounds.rename({"org_id": "other_id"})
        return (
            self._coinvestors(ev)
            .join(rounds_of.select("other_id", "round_id", "date", "is_lead"), on="other_id")
            .filter(pl.col("date") < pl.col("cut"))
            .join(self._own_rounds(ev), on=["event_id", "round_id"], how="anti")
            # a round of two co-investors counts once; lead if any of them was
            .group_by("event_id", "cut", "round_id", "date")
            .agg(pl.col("is_lead").any())
        )

    def _market(self, ev: pl.DataFrame) -> pl.DataFrame:
        months = self.opts["market_months"]
        return (
            ev.select("event_id", "cut", pl.col("cut").dt.offset_by(f"-{months}mo").alias("_start"))
            .join_where(self.rounds, pl.col("date") < pl.col("cut"), pl.col("date") >= pl.col("_start"))
            .with_columns(pl.lit(None, dtype=pl.Boolean).alias("is_lead"))
        )


def represented_org(events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.Series:
    """The org of each event's person at the cut, as ``histories.org_at_t`` says (never read from the chosen
    rounds, which are the answer): ``last_round`` = :func:`org_of_last_round`, ``affiliation`` = :func:`org_at_t`.
    """
    if pipeline["histories"]["org_at_t"] == "affiliation":
        return org_at_t(events, tables["affiliations"])
    return org_of_last_round(events, tables["person_rounds"])


def org_of_last_round(events: pl.DataFrame, person_rounds: pl.DataFrame) -> pl.Series:
    """The org (an institutional investor, ``person_rounds.org_id``) of each event's person's latest round with
    one, dated before the cut; ties on the date go to the smallest org id. Null when there is none (an angel
    only, or no round with an org)."""
    keyed = events.select("person_id", "cut").with_row_index("_row")
    best = (
        keyed.join(person_rounds.select("person_id", "date", "org_id").drop_nulls("org_id"), on="person_id")
        .filter(pl.col("date") < pl.col("cut"))
        .sort("_row", "date", "org_id", descending=[False, True, False])
        .unique("_row", keep="first")
        .select("_row", "org_id")
    )
    return keyed.join(best, on="_row", how="left").sort("_row")["org_id"]


def org_at_t(events: pl.DataFrame, affiliations: pl.DataFrame) -> pl.Series:
    """The org each event's person is affiliated with at the cut, from ``affiliations``.

    The latest affiliation started in a year **before** the cut's year (years only
    are known: an affiliation of the same year may start after the cut), not ended
    before it (an end year is used only when it is earlier than the cut's year).
    Ties go to the lowest org id. Null when there is none.
    """
    keyed = events.select("person_id", "cut").with_row_index("_row")
    best = (
        keyed.join(affiliations.drop_nulls("start_year"), on="person_id")
        .filter(
            pl.col("start_year") < pl.col("cut").dt.year(),
            pl.col("end_year").is_null() | (pl.col("end_year") >= pl.col("cut").dt.year()),
        )
        .sort("_row", "start_year", "org_id", descending=[False, True, False])
        .unique("_row", keep="first")
        .select("_row", "org_id")
    )
    return keyed.join(best, on="_row", how="left").sort("_row")["org_id"]
