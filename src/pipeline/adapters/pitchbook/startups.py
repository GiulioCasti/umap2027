"""PitchBook adapter: the startup of every round as of the year before the round (table ``startups``).

For a round of year Y every value uses only information dated in Y-1 or earlier, so it is
known before the cut of any event the round is a candidate of (the cut is in Y) and before
the date of any history round:

- ``path``: the company's completed deals dated by Y-1. ``first`` = none, ``non_vc`` = at
  least one of ``pitchbook.startups.non_vc_types`` (accelerator, angel, grant, spin-off,
  crowdfunding, debt), ``other`` = only other types (VC rounds above all);
- the team: the people of ``CompanyBoardTeamRelation`` (management team and board) present
  in Y-1. A spell starts at the earliest declared start date of the person's appointments;
  a founder without one starts at the founding year (being a founder means being there from
  the start), anyone else without one is left out; a start before the founding year moves
  to it. It ends at the latest declared end date, or never if an appointment has none.
  ``IsCurrent`` (the status at extraction time) is never read;
- ``team_size``: people present in Y-1 (null = no one known: the team is unknown, not empty).
"""

from __future__ import annotations

from typing import Any

import polars as pl

from pipeline.common.expressions import MISSING_TOKENS, nullify, parse_date
from pipeline.common.io import read_raw
from pipeline.config import PanelConfig


def _as_of(rounds: pl.DataFrame) -> pl.DataFrame:
    return rounds.select("round_id", "company_id", (pl.col("date").dt.year() - 1).cast(pl.Int64).alias("as_of"))


def funding_path(rounds: pl.DataFrame, deals: pl.DataFrame, non_vc_types: list[str]) -> pl.DataFrame:
    """``round_id``, ``path`` from the company's completed deals (``CompanyID``, ``DealDate``, ``DealType``,
    ``DealStatus``) dated by the year before the round."""
    prior = (
        _as_of(rounds)
        .join(
            deals.filter(pl.col("DealStatus") == "Completed")
            .drop_nulls("DealDate")
            .select(pl.col("CompanyID").alias("company_id"), pl.col("DealDate").dt.year().alias("_y"), "DealType"),
            on="company_id",
        )
        .filter(pl.col("_y") <= pl.col("as_of"))
        .group_by("round_id")
        .agg(pl.col("DealType").is_in(non_vc_types).any().alias("_non_vc"))
    )
    return (
        rounds.select("round_id")
        .join(prior, on="round_id", how="left")
        .select(
            "round_id",
            pl.when(pl.col("_non_vc").is_null())
            .then(pl.lit("first"))
            .when(pl.col("_non_vc"))
            .then(pl.lit("non_vc"))
            .otherwise(pl.lit("other"))
            .alias("path"),
        )
    )


def read_board(cfg: PanelConfig, companies: pl.DataFrame) -> pl.DataFrame:
    """The rows of ``CompanyBoardTeamRelation`` of the companies, with the columns :func:`team_spells` reads."""
    return nullify(
        read_raw(cfg, "CompanyBoardTeamRelation", ["CompanyID", "PersonID", "FullTitle", "StartDate", "EndDate"]),
        MISSING_TOKENS,
    ).filter(pl.col("CompanyID").is_in(companies["company_id"].implode()))


def team_spells(board: pl.DataFrame, companies: pl.DataFrame, founder: str, assistant: str) -> pl.DataFrame:
    """One spell per (company, person) of the board table (``CompanyID``, ``PersonID``, ``FullTitle``,
    ``StartDate``, ``EndDate`` as text): ``company_id``, ``person_id``, ``start``, ``end`` (years; end null = open)."""
    title = pl.col("FullTitle").fill_null("").str.replace_all(f"(?i){assistant}", "")
    spells = (
        board.with_columns(
            parse_date(pl.col("StartDate")).dt.year().alias("_s"),
            parse_date(pl.col("EndDate")).dt.year().alias("_e"),
            title.str.contains(f"(?i){founder}").alias("_founder"),
        )
        .group_by(pl.col("CompanyID").alias("company_id"), pl.col("PersonID").alias("person_id"))
        .agg(
            pl.col("_s").min(),
            pl.when(pl.col("_e").is_null().any()).then(None).otherwise(pl.col("_e").max()).alias("end"),
            pl.col("_founder").any(),
        )
        .join(companies.select("company_id", "year_founded"), on="company_id", how="left")
    )
    start = (
        pl.when(pl.col("_s").is_not_null())
        .then(pl.max_horizontal("_s", "year_founded"))
        .when(pl.col("_founder"))
        .then(pl.col("year_founded"))
    )
    return (
        spells.with_columns(start.cast(pl.Int64).alias("start"), pl.col("end").cast(pl.Int64))
        .drop_nulls("start")
        .select("company_id", "person_id", "start", "end")
    )


def present(rounds: pl.DataFrame, spells: pl.DataFrame) -> pl.DataFrame:
    """``round_id``, ``person_id``, ``as_of``: the people present in the company's team in the year before the round."""
    return (
        _as_of(rounds)
        .join(spells, on="company_id")
        .filter((pl.col("start") <= pl.col("as_of")) & (pl.col("end").is_null() | (pl.col("end") >= pl.col("as_of"))))
        .select("round_id", "person_id", "as_of")
    )


def combine(rounds: pl.DataFrame, path: pl.DataFrame, team: pl.DataFrame) -> pl.DataFrame:
    """One row per round: ``path`` and ``team_size``, the people of ``team`` (:func:`present`)."""
    size = team.group_by("round_id").agg(pl.len().cast(pl.Int64).alias("team_size"))
    return rounds.select("round_id").join(path, on="round_id", how="left").join(size, on="round_id", how="left")


def build_startups(
    cfg: PanelConfig, rounds: pl.DataFrame, companies: pl.DataFrame, deals: pl.DataFrame, options: dict[str, Any]
) -> pl.DataFrame:
    """The ``startups`` table: :func:`funding_path`, :func:`read_board` -> :func:`team_spells` -> :func:`present`,
    :func:`combine`."""
    opts = options["startups"]
    spells = team_spells(
        read_board(cfg, companies), companies, opts["founder_pattern"], opts["founder_assistant_pattern"]
    )
    return combine(rounds, funding_path(rounds, deals, opts["non_vc_types"]), present(rounds, spells))
