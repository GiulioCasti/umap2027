"""Step 3: the choice set of every event.

The candidates of an event are every VC round of the same quarter, except the
other rounds the same person invested in that quarter, the rounds of companies
already in the portfolio of the person or of the entity they represent in the chosen
round before the cut (as in :func:`pipeline.events.new_investments`, where an investment
there is a follow-on and never an event), and the other rounds of the chosen
company in that quarter (a duplicate, another close of the same raise or the next round:
never an independent alternative). The chosen round is always among them, exactly once,
and every other candidate is of another company.

All events of all windows times ~3,000 rounds per quarter would be ~90M rows, too
many to hold at once, so the set is built **one quarter at a time**
(:func:`iter_candidates`); :func:`candidate_stats` summarises it the same way.

Every model sees, per event, the chosen round and the same uniform sample of the other
candidates (:func:`sample_eval`, 499 by default: the metrics compare across windows and
settings); training uses :func:`sample_train`, the same draw. With
``eval_sampler.within_mandate`` the negatives are drawn only among the candidates **in the
mandate** of the chosen round (same values of ``candidates.mandate``, stage and country by
default): how well a model tells apart rounds a fund could equally do, beyond filtering out
the ones it would never do.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterator
from typing import Any

import numpy as np
import polars as pl


def _round_attributes(tables: dict[str, pl.DataFrame], attributes: list[str]) -> pl.DataFrame:
    """Rounds with the company columns the hard definition needs."""
    company_cols = [a for a in attributes if a in tables["companies"].columns]
    return tables["rounds"].join(tables["companies"].select("company_id", *company_cols), on="company_id", how="left")


def _compared(pipeline: dict[str, Any]) -> list[str]:
    """The columns compared with the chosen round: ``hard_definition`` and ``mandate``."""
    c = pipeline["candidates"]
    return list(dict.fromkeys([*c["hard_definition"], *c["mandate"]]))


def candidate_pool(tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """The rounds that can be candidates, with their quarter and the hard and mandate attributes.

    With ``events.exclude_jan1_rounds`` the rounds dated 1 January or repaired are
    not candidates either (their quarter is not known).
    """
    attributes = _compared(pipeline)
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
        ``candidates.hard_definition`` with the chosen round), ``in_mandate`` (shares all of
        ``candidates.mandate``); both false for the chosen round, and both read the answer.
    """
    attributes = _compared(pipeline)
    pool = candidate_pool(tables, pipeline) if pool is None else pool
    chosen = _round_attributes(tables, attributes).select(
        pl.col("round_id").alias("_chosen"), *[pl.col(a).alias(f"_chosen_{a}") for a in attributes]
    )
    ev = (
        events.select("event_id", "person_id", "entity_id", "quarter", "cut", pl.col("round_id").alias("_chosen"))
        .join(chosen, on="_chosen", how="left")
        .join(
            tables["rounds"].select(pl.col("round_id").alias("_chosen"), pl.col("company_id").alias("_chosen_company")),
            on="_chosen",
        )
    )
    pr = tables["person_rounds"].join(tables["rounds"].select("round_id", "company_id", "quarter"), on="round_id")
    # The person's own rounds of that quarter: chosen too, so they are not alternatives.
    own = pr.select("person_id", "quarter", "round_id").unique().with_columns(pl.lit(True).alias("_own"))
    # The portfolio before the cut of the person and of the entity they represent in the chosen round.
    company = tables["rounds"].select("round_id", "company_id")
    entity = (
        tables["org_rounds"]
        .join(company, on="round_id")
        .select(pl.col("org_id").alias("entity_id"), "company_id", "date")
    )
    portfolio = (
        pl.concat(
            [
                ev.select("event_id", "cut", "person_id").join(
                    pr.select("person_id", "company_id", "date"), on="person_id"
                ),
                ev.select("event_id", "cut", "entity_id").drop_nulls("entity_id").join(entity, on="entity_id"),
            ],
            how="diagonal",
        )
        .filter(pl.col("date") < pl.col("cut"))
        .select("event_id", "company_id")
        .unique()
        .with_columns(pl.lit(True).alias("_held"))
    )
    same = {a: (pl.col(a) == pl.col(f"_chosen_{a}")).fill_null(False) for a in attributes}
    hard = pl.any_horizontal([same[a] for a in pipeline["candidates"]["hard_definition"]])
    mandate = pl.all_horizontal([same[a] for a in pipeline["candidates"]["mandate"]])
    return (
        ev.join(pool, on="quarter")
        .join(own, on=["person_id", "quarter", "round_id"], how="left")
        .join(portfolio, on=["event_id", "company_id"], how="left")
        .with_columns((pl.col("round_id") == pl.col("_chosen")).alias("is_chosen"))
        .filter(
            pl.col("is_chosen")
            | (
                pl.col("_own").is_null()
                & pl.col("_held").is_null()
                & (pl.col("company_id") != pl.col("_chosen_company"))
            )
        )
        .with_columns(
            (hard & ~pl.col("is_chosen")).alias("is_hard"), (mandate & ~pl.col("is_chosen")).alias("in_mandate")
        )
        .select("event_id", "round_id", "is_chosen", "is_hard", "in_mandate")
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
    stats = (
        events.select("event_id", "window", "split")
        .join(pl.concat(parts), on="event_id", how="left")
        .with_columns(pl.col("n_candidates", "n_hard", "n_chosen").fill_null(0))
    )
    wrong = stats.filter(pl.col("n_chosen") != 1).height
    if wrong:
        raise ValueError(f"candidates: the chosen round is not present exactly once in {wrong} events")
    return stats


def sample_negatives(
    candidates: pl.DataFrame,
    n_negatives: int | None,
    seed: int,
    hard_share: float | None = None,
    within: str | None = None,
) -> pl.DataFrame:
    """Keep each event's chosen round and ``n_negatives`` of its other candidates, drawn uniformly
    (``hard_share`` of them hard, fewer when the event has not enough); all of them when it has
    fewer, or with ``n_negatives`` null. ``within``: a boolean column; only the negatives where it
    is true can be drawn (``in_mandate``), and an event with none of them is left out.

    The draw of an event depends only on its ``event_id``, its candidates and ``seed`` (one
    generator per event, over its candidates sorted by ``round_id``): an event gets the same
    sample whatever other events are in the batch.
    """
    ordered = candidates.sort("event_id", "round_id")
    if within is not None:
        # an event with no negative left is dropped: its chosen round would be first by construction
        ordered = ordered.filter(pl.col("is_chosen") | pl.col(within)).filter(pl.col(within).any().over("event_id"))
    if n_negatives is None or ordered.is_empty():
        return ordered
    u = np.empty(ordered.height)
    ids = ordered["event_id"]
    starts = (
        np.flatnonzero(np.r_[True, (ids[1:] != ids[:-1]).to_numpy()]) if ordered.height else np.array([], dtype=int)
    )
    for start, end in zip(starts, np.r_[starts[1:], ordered.height], strict=True):
        rng = np.random.default_rng([seed, zlib.crc32(ids[int(start)].encode())])
        u[start:end] = rng.random(end - start)
    ordered = ordered.with_columns(pl.Series("_u", u))
    negatives = ordered.filter(~pl.col("is_chosen"))
    if hard_share is None:
        keep = negatives.filter(pl.col("_u").rank("ordinal").over("event_id") <= n_negatives)
    else:
        n_hard = round(n_negatives * hard_share)
        keep = negatives.filter(
            pl.col("_u").rank("ordinal").over("event_id", "is_hard")
            <= pl.when(pl.col("is_hard")).then(n_hard).otherwise(n_negatives - n_hard)
        )
    return pl.concat([ordered.filter(pl.col("is_chosen")), keep]).drop("_u").sort("event_id", "round_id")


def sample_train(candidates: pl.DataFrame, pipeline: dict[str, Any]) -> pl.DataFrame:
    """The training candidates: :func:`sample_negatives` with ``candidates.train_sampler``."""
    opts = pipeline["candidates"]["train_sampler"]
    return sample_negatives(candidates, opts["n_negatives"], pipeline["seeds"]["candidates"], opts["hard_share"])


def sample_eval(candidates: pl.DataFrame, pipeline: dict[str, Any]) -> pl.DataFrame:
    """The candidates every model is scored on: :func:`sample_negatives` with ``candidates.eval_sampler``
    (uniform; ``n_negatives`` null = all the quarter's candidates; ``within_mandate``: only among the
    candidates in the chosen round's mandate)."""
    opts = pipeline["candidates"]["eval_sampler"]
    within = "in_mandate" if opts.get("within_mandate") else None
    return sample_negatives(candidates, opts["n_negatives"], pipeline["seeds"]["candidates"], within=within)
