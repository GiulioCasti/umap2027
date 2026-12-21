"""Step 3: the choice set of every event.

The candidates of an event (a person in a quarter) are every VC round of that quarter, the uncompleted ones
included (``candidates.uncompleted``: rounds that were open but never closed, always negatives, table
``uncompleted_rounds``), except the person's other rounds of the quarter that are not choices (follow-ons, uncompleted rounds
they were in talks for, ...),
the rounds of companies already in the portfolio of the person or of their org at the cut
(:func:`pipeline.histories.represented_org`, never the org of a chosen round, which is the
answer), before the cut (as in :mod:`pipeline.events`, where an investment there is never a
choice), and the other rounds of a chosen company in that quarter (a duplicate, another close
of the same raise or the next round: never an independent alternative). Every choice of the event is among them, exactly
once, as a positive of the same list.

All events of all windows times ~3,000 rounds per quarter would be ~90M rows, too
many to hold at once, so the set is built **one quarter at a time**
(:func:`iter_candidates`); :func:`candidate_stats` summarises it the same way.

Every model is scored, per event, on all the candidates of the quarter. Training uses
:func:`sample_train`: one list per event of ``candidates.train_sampler.n_candidates`` (1,000), its
n chosen rounds and 1,000 − n uniform negatives, all the candidates when the quarter has fewer.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterator
from typing import Any

import numpy as np
import polars as pl

from pipeline.events import chosen
from pipeline.histories import represented_org
from pipeline.schema import all_rounds


def candidate_pool(tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """The rounds that can be candidates, with their quarter and company.

    With ``events.exclude_jan1_rounds`` the rounds dated 1 January or repaired are
    not candidates either (their quarter is not known). With ``candidates.uncompleted`` the
    uncompleted rounds are candidates too.
    """
    pool = all_rounds(tables) if pipeline["candidates"]["uncompleted"] else tables["rounds"]
    if pipeline["events"]["exclude_jan1_rounds"]:
        pool = pool.filter(pl.col("date_quality") == "declared")
    return pool.select("quarter", "round_id", "company_id")


def build_candidates(
    events: pl.DataFrame,
    tables: dict[str, pl.DataFrame],
    pipeline: dict[str, Any],
    pool: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Candidates of ``events``: one row per (event, candidate round), every choice of the event among them.

    Pass a subset of events (one quarter, see :func:`iter_candidates`): the result
    has one row per event per round of its quarter.

    :return: ``event_id``, ``round_id``, ``is_chosen`` (the answer).
    """
    pool = candidate_pool(tables, pipeline) if pool is None else pool
    picks = chosen(events).select("event_id", "round_id", "company_id")
    company = tables["rounds"].select("round_id", "company_id")
    pr = tables["person_rounds"].join(tables["rounds"].select("round_id", "company_id", "quarter"), on="round_id")
    # The person's other rounds of that quarter (follow-ons, uncompleted rounds in talks, ...): neither chosen nor
    # alternatives.
    talks = tables["uncompleted_people"].join(tables["uncompleted_rounds"].select("round_id", "quarter"), on="round_id")
    keys = ["person_id", "quarter", "round_id"]
    own = pl.concat([pr.select(keys), talks.select(keys)]).unique().with_columns(pl.lit(True).alias("_own"))
    # The portfolio before the cut of the person and of their org at the cut (never read from the choices).
    org = (
        events.select("event_id", "cut")
        .with_columns(represented_org(events, tables, pipeline).alias("org_id"))
        .drop_nulls("org_id")
    )
    org_rounds = tables["org_rounds"].join(company, on="round_id").select("org_id", "company_id", "date")
    portfolio = (
        pl.concat(
            [
                events.select("event_id", "cut", "person_id").join(
                    pr.select("person_id", "company_id", "date"), on="person_id"
                ),
                org.join(org_rounds, on="org_id"),
            ],
            how="diagonal",
        )
        .filter(pl.col("date") < pl.col("cut"))
        .select("event_id", "company_id")
        .unique()
        .with_columns(pl.lit(True).alias("_held"))
    )
    # The other rounds of a chosen company in that quarter: a duplicate, another close of the same raise or the
    # next round, never an independent alternative.
    same_company = picks.select("event_id", "company_id").unique().with_columns(pl.lit(True).alias("_same"))
    cands = (
        events.select("event_id", "person_id", "quarter")
        .join(pool, on="quarter")
        .join(
            picks.select("event_id", "round_id", pl.lit(True).alias("is_chosen")),
            on=["event_id", "round_id"],
            how="left",
        )
        .with_columns(pl.col("is_chosen").fill_null(False))
        .join(own, on=["person_id", "quarter", "round_id"], how="left")
        .join(portfolio, on=["event_id", "company_id"], how="left")
        .join(same_company, on=["event_id", "company_id"], how="left")
        .filter(
            pl.col("is_chosen") | (pl.col("_own").is_null() & pl.col("_held").is_null() & pl.col("_same").is_null())
        )
    )
    return cands.select("event_id", "round_id", "is_chosen").sort("event_id", "round_id")


def iter_candidates(
    events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]
) -> Iterator[tuple[str, pl.DataFrame]]:
    """``(quarter, candidates of that quarter's events)``, quarter by quarter."""
    pool = candidate_pool(tables, pipeline)
    for quarter in sorted(events["quarter"].unique()):
        yield quarter, build_candidates(events.filter(pl.col("quarter") == quarter), tables, pipeline, pool)


def candidate_stats(events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """Per event: number of candidates and of chosen rounds.

    :raises ValueError: If some event does not hold each of its choices exactly once.
    """
    parts = [
        c.group_by("event_id").agg(
            pl.len().alias("n_candidates"),
            pl.col("is_chosen").sum().alias("n_chosen"),
        )
        for _, c in iter_candidates(events, tables, pipeline)
    ]
    stats = (
        events.select("event_id", "window", "split", pl.col("choices").list.len().alias("_k"))
        .join(pl.concat(parts), on="event_id", how="left")
        .with_columns(pl.col("n_candidates", "n_chosen").fill_null(0))
    )
    wrong = stats.filter(pl.col("n_chosen") != pl.col("_k")).height
    if wrong:
        raise ValueError(f"candidates: the chosen rounds are not each present once in {wrong} events")
    stats = stats.drop("_k")
    return stats


def sample_candidates(candidates: pl.DataFrame, n_candidates: int | None, seed: int) -> pl.DataFrame:
    """Keep each event's chosen rounds and enough of its other candidates, drawn uniformly, for ``n_candidates``
    in all (the chosen rounds included); all of them when it has fewer, or with ``n_candidates`` null.

    The draw of an event depends only on its ``event_id``, its candidates and ``seed`` (one
    generator per event, over its candidates sorted by ``round_id``): an event gets the same
    sample whatever other events are in the batch.
    """
    ordered = candidates.sort("event_id", "round_id")
    if n_candidates is None or ordered.is_empty():
        return ordered
    u = np.empty(ordered.height)
    ids = ordered["event_id"]
    starts = np.flatnonzero(np.r_[True, (ids[1:] != ids[:-1]).to_numpy()])
    for start, end in zip(starts, np.r_[starts[1:], ordered.height], strict=True):
        rng = np.random.default_rng([seed, zlib.crc32(ids[int(start)].encode())])
        u[start:end] = rng.random(end - start)
    room = n_candidates - pl.col("is_chosen").sum().over("event_id").cast(pl.Int64)  # unsigned would wrap
    negatives = ordered.with_columns(pl.Series("_u", u), room.alias("_room")).filter(~pl.col("is_chosen"))
    keep = negatives.filter(pl.col("_u").rank("ordinal").over("event_id") <= pl.col("_room")).drop("_u", "_room")
    return pl.concat([ordered.filter(pl.col("is_chosen")), keep]).sort("event_id", "round_id")


def sample_train(candidates: pl.DataFrame, pipeline: dict[str, Any]) -> pl.DataFrame:
    """The training candidates: :func:`sample_candidates` with ``candidates.train_sampler``."""
    n = pipeline["candidates"]["train_sampler"]["n_candidates"]
    return sample_candidates(candidates, n, pipeline["seeds"]["candidates"])
