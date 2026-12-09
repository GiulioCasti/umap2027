"""Step 5: the person at the cut, one row per event (for the gate and the analyses).

Everything is computed from information dated before ``cut``:

- ``investor_type``: the category of the person's org at the cut, "Angel (individual)" when there is
  none (:func:`pipeline.events.with_investor_type`; never read from the chosen rounds);
- ``n_past_rounds`` and ``years_since_last``: the person's rounds with date < cut;
- ``role_group``: the group of the declared level (``affiliations.role``) of the
  person's position at the org represented at the cut (:func:`pipeline.histories.represented_org`), among the
  positions started in a year before the cut's year and not ended before it
  (``IsCurrent`` is never read); grouped by ``person_features.role_groups``.
  ``role_group`` is ``unknown`` when there is an org but no datable position (the
  gap is not random: it depends on how well PitchBook knows the person), null when
  there is no org (angels);
- ``org_size`` / ``org_median_round_amount``: the org's measures of
  ``tables["org_years"]`` at year ``cut.year - 1`` or the latest earlier year (a
  year's measures include the rounds of that whole year, so the cut's own year
  would hold rounds after the cut).

Missing values stay missing (``role_group: unknown`` is a label, not an imputed role).
"""

from __future__ import annotations

from typing import Any

import polars as pl

from pipeline.events import with_investor_type
from pipeline.histories import represented_org

S, I, F = pl.String, pl.Int64, pl.Float64

FEATURES_SCHEMA: dict[str, pl.DataType] = {
    "event_id": S,
    "investor_type": S,
    "n_past_rounds": I,
    "years_since_last": F,
    "org_at_t": S,
    "role_group": S,
    "org_size": I,
    "org_median_round_amount": F,
}


def role_group(role: pl.Expr, groups: dict[str, list[str]]) -> pl.Expr:
    """The group of a role (``other`` if listed nowhere; null stays null)."""
    mapping = {r: g for g, roles in groups.items() for r in roles}
    return pl.when(role.is_null()).then(None).otherwise(role.replace_strict(mapping, default="other", return_dtype=S))


def roles(ev: pl.DataFrame, affiliations: pl.DataFrame, groups: dict[str, list[str]]) -> pl.DataFrame:
    """Role at ``org_at_t`` (``role`` and its ``role_group``): the latest position started before
    the cut's year and not ended before it; ties go to the most senior group (order of ``groups``),
    then by name. Only ``role_group`` goes into the features."""
    rank = {g: i for i, g in enumerate(groups)}
    return (
        ev.select("event_id", "person_id", "org_at_t", "cut")
        .join(
            affiliations.drop_nulls("role").drop_nulls("start_year"),
            left_on=["person_id", "org_at_t"],
            right_on=["person_id", "org_id"],
        )
        .filter(
            pl.col("start_year") < pl.col("cut").dt.year(),
            pl.col("end_year").is_null() | (pl.col("end_year") >= pl.col("cut").dt.year()),
        )
        .with_columns(role_group(pl.col("role"), groups).alias("role_group"))
        .with_columns(pl.col("role_group").replace_strict(rank, default=len(rank), return_dtype=I).alias("_rank"))
        .sort("event_id", "start_year", "_rank", "role", descending=[False, True, False, False])
        .unique("event_id", keep="first")
        .select("event_id", "role", "role_group", "start_year")
    )


def org_size(ev: pl.DataFrame, org_years: pl.DataFrame) -> pl.DataFrame:
    """The org's measures at ``cut.year - 1`` or the latest earlier year (join by year)."""
    left = ev.select("event_id", "org_at_t", (pl.col("cut").dt.year() - 1).cast(I).alias("_year")).drop_nulls(
        "org_at_t"
    )
    return (
        left.sort("_year")
        .join_asof(
            org_years.rename({"org_id": "org_at_t", "year": "_org_year"}).sort("_org_year"),
            left_on="_year",
            right_on="_org_year",
            by="org_at_t",
            strategy="backward",
            check_sortedness=False,
        )
        .select(
            "event_id",
            pl.col("n_investments").alias("org_size"),
            pl.col("median_round_amount").alias("org_median_round_amount"),
            "_org_year",
        )
    )


def person_at_cut(events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """``event_id``, ``person_id``, ``cut``, ``investor_type`` and ``org_at_t``
    (:func:`pipeline.histories.represented_org`, the same org as the histories)."""
    return (
        with_investor_type(events, tables, pipeline)
        .select("event_id", "person_id", "cut", "investor_type")
        .with_columns(represented_org(events, tables, pipeline).alias("org_at_t"))
    )


def past_rounds(ev: pl.DataFrame, person_rounds: pl.DataFrame) -> pl.DataFrame:
    """Per event: ``n_past_rounds`` (the person's rounds with date < cut) and ``_last`` (the latest)."""
    return (
        ev.select("event_id", "person_id", "cut")
        .join(person_rounds.select("person_id", "date"), on="person_id")
        .filter(pl.col("date") < pl.col("cut"))
        .group_by("event_id")
        .agg(pl.len().cast(I).alias("n_past_rounds"), pl.col("date").max().alias("_last"))
    )


def combine(ev: pl.DataFrame, past: pl.DataFrame, role_rows: pl.DataFrame, sizes: pl.DataFrame) -> pl.DataFrame:
    """The pieces in one row per event, as :data:`FEATURES_SCHEMA`; checked by :func:`check_person_features`.

    ``role_group`` = ``unknown`` when there is an org but no datable position.
    """
    out = (
        ev.join(past, on="event_id", how="left")
        .join(role_rows, on="event_id", how="left")
        .join(sizes, on="event_id", how="left")
        .with_columns(
            pl.col("n_past_rounds").fill_null(0),
            ((pl.col("cut") - pl.col("_last")).dt.total_days() / 365.25).alias("years_since_last"),
            # an org but no datable position: a group of its own, not a missing value
            pl.when(pl.col("org_at_t").is_not_null() & pl.col("role_group").is_null())
            .then(pl.lit("unknown"))
            .otherwise(pl.col("role_group"))
            .alias("role_group"),
        )
    )
    check_person_features(out)
    return out.select(list(FEATURES_SCHEMA)).sort("event_id")


def build_person_features(
    events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]
) -> pl.DataFrame:
    """One row per event: :func:`person_at_cut`, :func:`past_rounds`, :func:`roles`,
    :func:`org_size`, :func:`combine`."""
    ev = person_at_cut(events, tables, pipeline)
    return combine(
        ev,
        past_rounds(ev, tables["person_rounds"]),
        roles(ev, tables["affiliations"], pipeline["person_features"]["role_groups"]),
        org_size(ev, tables["org_years"]),
    )


def check_person_features(features: pl.DataFrame) -> None:
    """Types, one row per event, and no information dated at or after the cut.

    Expects the working columns ``cut``, ``_last``, ``start_year`` and ``_org_year``.

    :raises ValueError: On any violation.
    """
    errors = [
        f"{c}: {features.schema.get(c)} instead of {t}"
        for c, t in FEATURES_SCHEMA.items()
        if features.schema.get(c) != t
    ]
    year = pl.col("cut").dt.year()
    checks = {
        "duplicated event_id": features["event_id"].is_duplicated().sum(),
        "last round not before the cut": features.filter(pl.col("_last") >= pl.col("cut")).height,
        "role started in the cut's year or later": features.filter(pl.col("start_year") >= year).height,
        "org measures of the cut's year or later": features.filter(pl.col("_org_year") >= year).height,
        "role group without an org": features.filter(
            pl.col("role_group").is_not_null() & pl.col("org_at_t").is_null()
        ).height,
    }
    errors += [f"{k} ({v} rows)" for k, v in checks.items() if v]
    if errors:
        raise ValueError("person_features: " + "; ".join(errors))
