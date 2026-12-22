"""The candidate's own attributes, the same for every model (:mod:`pipeline.models.tokens` reads them as
cells, :mod:`pipeline.models.lgbm` as columns): what a round is, read from the tables, never from the
answer.

- :func:`round_cells`: sector, stage, country, path (strings); amount (log1p of millions), company age
  (years at the round), team size (as of the year before the round), the stage as a number (its place in
  ``pitchbook.round_types``: Angel < Seed < Early < Later).

Only attributes, never the identity of the company or of its investors: no count of who already invested in it.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from pipeline.schema import all_rounds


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
