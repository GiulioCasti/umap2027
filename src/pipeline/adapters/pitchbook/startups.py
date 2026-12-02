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
- ``team_size``: people present in Y-1 (null = no one known: the team is unknown, not empty);
- ``team_women``: whether a woman is among them (null when the team is unknown or no
  gender is known). Gender is a fixed attribute of the person;
- ``team_experience``: mean over the team of the experience index of the survival study
  (:mod:`pipeline.adapters.pitchbook.team`): the person's roles started by Y-1, counted
  only with a declared date (``year_rule="strict"``: a role dated by its entity's founding
  year would count before it began), log(1 + count) of each role group standardised with
  the people present in the teams of that year or earlier (expanding window), then averaged.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from pipeline.adapters.pitchbook import people as _people
from pipeline.adapters.pitchbook import team as _team
from pipeline.adapters.pitchbook.people import ROLE_GROUPS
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


def team_people(spells: pl.DataFrame) -> pl.DataFrame:
    """``PersonID`` of every person with a spell (the frame the people readers take)."""
    return spells.select(pl.col("person_id").alias("PersonID")).unique()


def read_gender(cfg: PanelConfig, people: pl.DataFrame) -> pl.DataFrame:
    """``person_id``, ``gender`` (``Person.Gender``) of ``people`` (``PersonID``)."""
    return (
        nullify(read_raw(cfg, "Person", ["PersonID", "Gender"]), MISSING_TOKENS)
        .join(people, on="PersonID", how="semi")
        .select(pl.col("PersonID").alias("person_id"), pl.col("Gender").alias("gender"))
    )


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


def experience_index(
    rows: pl.DataFrame, spells: pl.DataFrame, experience: pl.DataFrame, last_year: int
) -> pl.DataFrame:
    """``rows`` (``person_id``, ``as_of``) with ``experience``: the index at ``as_of``.

    ``experience`` = :func:`people.experience_events` (cumulative role counts per person and year;
    a person with no dated role by a year counts 0). The scale of year y is the people present in
    any team in y or earlier (:func:`team.experience_parameters` with ``timed=True``)."""
    exp = experience.rename({"PersonID": "person_id", "year": "_exp_year"}).sort("_exp_year")

    def counts(df: pl.DataFrame) -> pl.DataFrame:
        return (
            df.sort("_year")
            .join_asof(
                exp, left_on="_year", right_on="_exp_year", by="person_id", strategy="backward", check_sortedness=False
            )
            .with_columns(pl.col(ROLE_GROUPS).fill_null(0))
        )

    population = (
        spells.select(
            "person_id",
            pl.int_ranges("start", pl.min_horizontal(pl.col("end").fill_null(last_year), pl.lit(last_year)) + 1).alias(
                "_year"
            ),
        )
        .explode("_year")
        .drop_nulls("_year")
        .unique()
    )
    params = _team.experience_parameters(counts(population).rename({"person_id": "PersonID"}), timed=True)
    with_counts = counts(rows.with_columns(pl.col("as_of").alias("_year"))).join(
        params.drop("_n"), on="_year", how="left"
    )
    index = pl.mean_horizontal([((pl.col(g) + 1).log() - pl.col(f"{g}_mean")) / pl.col(f"{g}_sd") for g in ROLE_GROUPS])
    # a year whose whole population has the same count has sd 0: the index is unknown there (0/0), not NaN
    return with_counts.with_columns(index.fill_nan(None).alias("experience")).select(*rows.columns, "experience")


def combine(rounds: pl.DataFrame, path: pl.DataFrame, team: pl.DataFrame, gender: pl.DataFrame) -> pl.DataFrame:
    """One row per round: ``path`` and the team aggregates (``team`` = :func:`present` with ``experience``)."""
    agg = (
        team.join(gender, on="person_id", how="left")
        .group_by("round_id")
        .agg(
            pl.len().cast(pl.Int64).alias("team_size"),
            pl.when(pl.col("gender").is_in(["Male", "Female"]).any())
            .then((pl.col("gender") == "Female").any())
            .alias("team_women"),
            pl.col("experience")
            .sort()
            .mean()
            .cast(pl.Float64)
            .alias("team_experience"),  # sorted: the same sum in every run
        )
    )
    return (
        rounds.select("round_id")
        .join(path, on="round_id", how="left")
        .join(agg, on="round_id", how="left")
        .select("round_id", "path", "team_size", "team_experience", "team_women")
    )


def build_startups(
    cfg: PanelConfig, rounds: pl.DataFrame, companies: pl.DataFrame, deals: pl.DataFrame, options: dict[str, Any]
) -> pl.DataFrame:
    """The ``startups`` table: :func:`funding_path`, :func:`read_board` -> :func:`team_spells` -> :func:`present`,
    :func:`experience_index`, :func:`read_gender`, :func:`combine`."""
    opts = options["startups"]
    spells = team_spells(
        read_board(cfg, companies), companies, opts["founder_pattern"], opts["founder_assistant_pattern"]
    )
    experience = _people.experience_events(cfg, team_people(spells), year_rule="strict")
    team = experience_index(present(rounds, spells), spells, experience, int(rounds["date"].dt.year().max()))
    return combine(
        rounds, funding_path(rounds, deals, opts["non_vc_types"]), team, read_gender(cfg, team_people(spells))
    )
