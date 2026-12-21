"""The candidate's own attributes, the same for every model (:mod:`pipeline.models.tokens` reads them as
cells, :mod:`pipeline.models.lgbm` as columns): what a round is, read from the tables, never from the
answer.

- :func:`round_cells`: sector, stage, country, path (strings); amount (log1p of millions), company age
  (years at the round), team size (as of the year before the round), the stage as a number (its place in
  ``pitchbook.round_types``: Angel < Seed < Early < Later).
- the access counts (:data:`PRIORS`): :func:`prior_network`, how many of the event's person's usual
  co-investors invested in the candidate's company before the cut; :func:`prior_org`, how many of the usual
  co-investors of the person's org at the cut did. Each belongs to its source and goes with it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from pipeline.schema import all_rounds


def prior_network(candidates: pl.DataFrame, tables: dict[str, pl.DataFrame], histories) -> np.ndarray:
    """For each row of ``candidates`` (``event_id``, ``round_id``, ``cut``): how many of the event's person's
    usual co-investors (:meth:`Histories.coinvestors`) invested in the candidate's company in a round dated
    before the cut. Never the candidate round (dated at or after the cut)."""
    return _held_by(candidates, tables, histories.coinvestors(candidates["event_id"].unique()))


def prior_org(candidates: pl.DataFrame, tables: dict[str, pl.DataFrame], histories) -> np.ndarray:
    """As :func:`prior_network`, for the usual co-investors of the event's org at the cut
    (:meth:`Histories.org_coinvestors`, never the org itself): 0 without an org at the cut. An investor in both
    networks counts in both."""
    return _held_by(candidates, tables, histories.org_coinvestors(candidates["event_id"].unique()))


#: The access counts by source: the column ``prior_<source>``, there only when the source is active.
PRIORS = {"network": prior_network, "org": prior_org}


def _held_by(candidates: pl.DataFrame, tables: dict[str, pl.DataFrame], investors: pl.DataFrame) -> np.ndarray:
    """For each row of ``candidates``: how many of its event's ``investors`` (``event_id``, ``org_id``) invested in
    the candidate's company in a round dated before the cut."""
    rounds = tables["rounds"].select("round_id", "company_id", "date")
    held = (
        candidates.select("event_id", "round_id", "cut")
        .unique()
        .join(all_rounds(tables).select("round_id", "company_id"), on="round_id")
        .join(
            rounds.select("company_id", pl.col("round_id").alias("prev"), pl.col("date").alias("prev_date")),
            on="company_id",
        )
        .filter(pl.col("prev_date") < pl.col("cut"))
        .join(tables["org_rounds"].select(pl.col("round_id").alias("prev"), "org_id"), on="prev")
        .join(investors, on=["event_id", "org_id"])
        .group_by("event_id", "round_id")
        .agg(pl.col("org_id").n_unique().alias("n"))
    )
    return (
        candidates.select("event_id", "round_id")
        .join(held, on=["event_id", "round_id"], how="left", maintain_order="left")["n"]
        .fill_null(0)
        .cast(pl.Float32)
        .to_numpy()
    )


def round_cells(tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """Every candidate round's own cells (the uncompleted ones with ``candidates.uncompleted``): ``round_id``, ``date``, sector, stage, country, path (strings), amount
    (log1p of millions), company_age (years at the round), team_size (as of the year before the round),
    stage_rank (the stage's place in ``pitchbook.round_types``)."""
    order = list(dict.fromkeys(pipeline["pitchbook"]["round_types"].values()))
    rank = {v: float(i) for i, v in enumerate(order)}
    return (
        (all_rounds(tables) if pipeline["candidates"]["uncompleted"] else tables["rounds"])
        .select("round_id", "company_id", "date", "stage", "amount")
        .join(
            tables["companies"].select("company_id", "industry_group", "country", "year_founded"),
            on="company_id",
            how="left",
        )
        .join(tables["startups"].select("round_id", "path", "team_size"), on="round_id", how="left")
        .select(
            "round_id",
            "date",
            pl.col("industry_group").fill_null("na").alias("sector"),
            "stage",
            "country",
            pl.col("path").fill_null("na"),
            pl.col("amount").log1p().alias("amount"),
            (pl.col("date").dt.year() - pl.col("year_founded")).cast(pl.Float64).alias("company_age"),
            pl.col("team_size").cast(pl.Float64),
            pl.col("stage").replace_strict(rank, default=None, return_dtype=pl.Float64).alias("stage_rank"),
        )
    )
