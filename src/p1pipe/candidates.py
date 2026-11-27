"""Step 3: the choice set of every event.

The candidates of an event are every VC round of the same quarter, except the
other rounds the same person invested in that quarter and the rounds of companies
already in the person's portfolio before the cut. The chosen round is always among
them, exactly once.

All events of all windows times ~3,000 rounds per quarter would be ~90M rows, too
many to hold at once, so the set is built **one quarter at a time**
(:func:`iter_candidates`); :func:`candidate_stats` summarises it the same way.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import polars as pl


def _round_attributes(tables: dict[str, pl.DataFrame], attributes: list[str]) -> pl.DataFrame:
    """Rounds with the company columns the hard definition needs."""
    company_cols = [a for a in attributes if a in tables["companies"].columns]
    return tables["rounds"].join(tables["companies"].select("company_id", *company_cols), on="company_id", how="left")


def candidate_pool(tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """The rounds that can be candidates, with their quarter and the hard attributes.

    With ``events.exclude_jan1_rounds`` the rounds dated 1 January or repaired are
    not candidates either (their quarter is not known).
    """
    attributes = pipeline["candidates"]["hard_definition"]
    pool = _round_attributes(tables, attributes)
    if pipeline["events"]["exclude_jan1_rounds"]:
        pool = pool.filter(pl.col("date_quality") == "declared")
    return pool.select("quarter", "round_id", "company_id", *attributes)


def build_candidates(
    events: pl.DataFrame,
    tables: dict[str, pl.DataFrame],
    pipeline: dict[str, Any],
    pool: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Candidates of ``events``: one row per (event, candidate round).

    Pass a subset of events (one quarter, see :func:`iter_candidates`): the result
    has one row per event per round of its quarter.

    :return: ``event_id``, ``round_id``, ``is_chosen``, ``is_hard`` (shares one of
        ``candidates.hard_definition`` with the chosen round; never the chosen one).
    """
    attributes = pipeline["candidates"]["hard_definition"]
    pool = candidate_pool(tables, pipeline) if pool is None else pool
    chosen = _round_attributes(tables, attributes).select(
        pl.col("round_id").alias("_chosen"), *[pl.col(a).alias(f"_chosen_{a}") for a in attributes]
    )
    ev = events.select("event_id", "person_id", "quarter", "cut", pl.col("round_id").alias("_chosen")).join(
        chosen, on="_chosen", how="left"
    )
    pr = tables["person_rounds"].join(tables["rounds"].select("round_id", "company_id", "quarter"), on="round_id")
    # The person's own rounds of that quarter: chosen too, so they are not alternatives.
    own = pr.select("person_id", "quarter", "round_id").unique().with_columns(pl.lit(True).alias("_own"))
    # The person's portfolio before the cut.
    portfolio = (
        ev.select("event_id", "person_id", "cut")
        .join(pr.select("person_id", "company_id", "date"), on="person_id")
        .filter(pl.col("date") < pl.col("cut"))
        .select("event_id", "company_id")
        .unique()
        .with_columns(pl.lit(True).alias("_held"))
    )
    hard = pl.any_horizontal([(pl.col(a) == pl.col(f"_chosen_{a}")).fill_null(False) for a in attributes])
    return (
        ev.join(pool, on="quarter")
        .join(own, on=["person_id", "quarter", "round_id"], how="left")
        .join(portfolio, on=["event_id", "company_id"], how="left")
        .with_columns((pl.col("round_id") == pl.col("_chosen")).alias("is_chosen"))
        .filter(pl.col("is_chosen") | (pl.col("_own").is_null() & pl.col("_held").is_null()))
        .with_columns((hard & ~pl.col("is_chosen")).alias("is_hard"))
        .select("event_id", "round_id", "is_chosen", "is_hard")
        .sort("event_id", "round_id")
    )


def iter_candidates(
    events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]
) -> Iterator[tuple[str, pl.DataFrame]]:
    """``(quarter, candidates of that quarter's events)``, quarter by quarter."""
    pool = candidate_pool(tables, pipeline)
    for quarter in sorted(events["quarter"].unique()):
        yield quarter, build_candidates(events.filter(pl.col("quarter") == quarter), tables, pipeline, pool)


def candidate_stats(events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """Per event: number of candidates, of hard candidates, and how often the chosen round appears.

    :raises ValueError: If the chosen round is not present exactly once for some event.
    """
    parts = [
        c.group_by("event_id").agg(
            pl.len().alias("n_candidates"),
            pl.col("is_hard").sum().alias("n_hard"),
            pl.col("is_chosen").sum().alias("n_chosen"),
        )
        for _, c in iter_candidates(events, tables, pipeline)
    ]
    stats = events.select("event_id", "window", "split").join(pl.concat(parts), on="event_id", how="left").with_columns(
        pl.col("n_candidates", "n_hard", "n_chosen").fill_null(0)
    )
    wrong = stats.filter(pl.col("n_chosen") != 1).height
    if wrong:
        raise ValueError(f"candidates: the chosen round is not present exactly once in {wrong} events")
    return stats


def sample_train(candidates: pl.DataFrame, pipeline: dict[str, Any]) -> pl.DataFrame:
    """Subsample the negatives of training events (``candidates.train_sampler``).

    Keeps the chosen round, plus ``n_negatives`` negatives per event, of which a
    share ``hard_share`` is hard (fewer when the event has not enough). With
    ``n_negatives: null`` nothing is sampled. Deterministic given ``seed``.
    """
    opts = pipeline["candidates"]["train_sampler"]
    n = opts["n_negatives"]
    if n is None:
        return candidates
    share = opts["hard_share"]
    quotas = {True: round(n * share), False: n - round(n * share)} if share is not None else None
    ordered = candidates.sort("event_id", "round_id")
    ordered = ordered.with_columns(pl.Series("_u", np.random.default_rng(opts["seed"]).random(ordered.height)))
    negatives = ordered.filter(~pl.col("is_chosen"))
    if quotas is None:
        keep = negatives.filter(pl.col("_u").rank("ordinal").over("event_id") <= n)
    else:
        keep = negatives.filter(
            pl.col("_u").rank("ordinal").over("event_id", "is_hard")
            <= pl.when(pl.col("is_hard")).then(quotas[True]).otherwise(quotas[False])
        )
    return pl.concat([ordered.filter(pl.col("is_chosen")), keep]).drop("_u").sort("event_id", "round_id")
