# Copied from tail-unica/the-future-is-not-a-feature, src/panel/team.py
# Adapted for the P1 pipeline (UMAP 2027): rows are (person, year) instead of
# (company, year, person); the degrees read off the name come from
# name_degree_flags (in the panel they came from people.person_attributes);
# aggregate_team and join_skeleton removed; experience_at added.
"""PitchBook adapter: the experience index and the education of a person as of a year.

The experience index of the panel project, rebuilt for rows of the form
(person, year). For each row the person's role counts and education are the ones
known by that year (as-of joins), the counts are compressed by a logarithm and
standardised, and the index is the mean of the three standardised counts.

Which year to pass is the caller's choice and is where leakage can enter: the
counts of a year include every role started in that year, so for an event at time
``t`` the safe year is the last complete one, ``t.year - 1``.

Usage, from the outputs of :mod:`p1pipe.adapters.pitchbook.people`::

    experience = people.experience_events(cfg, persons)
    education = people.education_by_year(people.classify_studies(cfg, rules), persons, rules)
    flags = team.name_degree_flags(cfg, persons, rules)
    rows = events.select("PersonID", (pl.col("t").dt.year() - 1).alias("year"))
    indexed = team.experience_at(rows, experience, education, flags, rules)
"""

from __future__ import annotations

import polars as pl

from p1pipe.adapters.pitchbook.people import ROLE_GROUPS
from p1pipe.common.expressions import MISSING_TOKENS, nullify
from p1pipe.common.io import read_raw
from p1pipe.config import PanelConfig, PanelRules

#: Mean and standard deviation of each role group, the parameters the experience
#: index is standardised with.
PARAMETER_COLUMNS = [f"{g}_{s}" for g in ROLE_GROUPS for s in ("mean", "sd")]

__all__ = [
    "PARAMETER_COLUMNS",
    "attach_person_attributes",
    "experience_at",
    "experience_index",
    "experience_parameters",
    "name_degree_flags",
]


def _log1p(group: str) -> pl.Expr:
    """The log of one plus a count, which is what gets standardised.

    :param group: Name of the role-group column.
    :return: The expression.
    """
    return (pl.col(group) + 1).log()


def _snapshot(table: pl.DataFrame, year_column: str) -> pl.DataFrame:
    """The last row of each person, that is their value at extraction time.

    :param table: A per-(person, year) table.
    :param year_column: Name of its year column.
    :return: One row per person.
    """
    return (
        table.sort("PersonID", year_column)
        .group_by("PersonID")
        .agg(pl.all().exclude(year_column).last())
    )


def name_degree_flags(cfg: PanelConfig, people: pl.DataFrame, rules: PanelRules) -> pl.DataFrame:
    """The degrees read off the person's name ("Ph.D", " JD", " MD").

    Taken from ``people.person_attributes`` of the panel project, which read the
    name from the board table (``PersonName``); here it is read from
    ``Person.FullName``. A degree in the name carries no date, so it counts in
    every year.

    :param cfg: Pipeline paths.
    :param people: Frame carrying the ``PersonID`` to cover.
    :param rules: Domain rules; ``name_degree_patterns`` is read.
    :return: One row per person, one boolean column per pattern.
    """
    ids = people.select("PersonID").unique()
    names = nullify(read_raw(cfg, "Person", ["PersonID", "FullName"]), MISSING_TOKENS).join(
        ids, on="PersonID", how="semi"
    )
    name = pl.col("FullName")
    return names.select(
        "PersonID",
        *[
            name.str.contains(pattern, literal=" " in pattern).fill_null(False).alias(flag)
            for flag, pattern in rules.name_degree_patterns.items()
        ],
    ).unique("PersonID", keep="first", maintain_order=True)


def attach_person_attributes(
    rows: pl.DataFrame,
    experience: pl.DataFrame,
    education: pl.DataFrame,
    name_flags: pl.DataFrame,
    rules: PanelRules,
    *,
    timed: bool,
    year_col: str = "year",
) -> pl.DataFrame:
    """Give every (person, year) row the role counts and the education of that year.

    With ``timed`` on, two as-of joins take the person's most recent row that is
    not later than the year of the row: a degree earned in 2018 therefore does not
    raise the education of the row of 2010. With ``timed`` off, both joins take the
    person's last row instead, which is their value at extraction time (snapshot).

    The degrees read off the name carry no date and apply in every year, so they
    override the table after the join, not before.

    :param rows: One row per (person, year), with ``PersonID`` and ``year_col``.
    :param experience: Output of :func:`p1pipe.adapters.pitchbook.people.experience_events`.
    :param education: Output of :func:`p1pipe.adapters.pitchbook.people.education_by_year`.
    :param name_flags: Output of :func:`name_degree_flags`.
    :param rules: Domain rules; the names of the name-degree flags are read.
    :param timed: Whether to read the attributes of the row's own year.
    :param year_col: Column of ``rows`` holding the as-of year.
    :return: ``rows`` with the counts, the education and the name flags attached.
    """
    experience = experience.rename({"year": "experience_year"})
    education = education.rename({"year": "education_year"})
    phd, jd, md = rules.name_degree_patterns
    out = (
        rows.with_row_index("_row")
        .with_columns(pl.col(year_col).cast(pl.Int64).alias("_year"))
        # The as-of joins need the frame sorted by year; _row puts the original
        # order back afterwards.
        .sort("_year")
    )
    if timed:
        out = out.join_asof(
            experience.sort("experience_year"),
            left_on="_year",
            right_on="experience_year",
            by="PersonID",
            strategy="backward",
        ).join_asof(
            education.sort("education_year"),
            left_on="_year",
            right_on="education_year",
            by="PersonID",
            strategy="backward",
        )
    else:
        out = out.join(_snapshot(experience, "experience_year"), on="PersonID", how="left").join(
            _snapshot(education, "education_year"), on="PersonID", how="left"
        )
    return (
        out.sort("_row")
        .join(name_flags, on="PersonID", how="left")
        .with_columns(pl.col(phd, jd, md).fill_null(False))
        # No role started by that year means no roles, not unknown. No degree by
        # that year means no education, as for someone who declares none.
        .with_columns(pl.col(*ROLE_GROUPS).fill_null(0))
        .with_columns(
            pl.when(pl.col(phd) | pl.col(jd) | pl.col(md))
            .then(len(rules.degree_hierarchy))
            .otherwise(pl.col("Highest_Degree"))
            .alias("Highest_Degree"),
            pl.when(pl.col(jd)).then(True).otherwise(pl.col("Is_Law")).alias("Is_Law"),
            pl.when(pl.col(md)).then(True).otherwise(pl.col("Is_Med")).alias("Is_Med"),
        )
    )


def experience_parameters(expanded: pl.DataFrame, *, timed: bool) -> pl.DataFrame:
    """The mean and standard deviation the experience index is standardised with.

    The population is the (person, year) pairs of the rows passed: pass the rows
    whose scale you want (for example every investor-person in every year), not
    only the test events.

    With ``timed`` on the parameters are computed **per year, over an expanding
    window**: for the row of a given year only the pairs of that year or earlier
    take part, so the scale of a year never depends on later years.

    With ``timed`` off the population is one row per person and the parameters are
    a single pair.

    The pairs are sorted before the aggregation: ``unique`` returns rows in an
    order that changes between runs, and the sum of many logs changes in its last
    digits with the order.

    :param expanded: Output of :func:`attach_person_attributes`.
    :param timed: Whether to standardise per year.
    :return: One row per year with the parameters and the size of the population,
        or a single row when ``timed`` is off.
    """
    if not timed:
        return (
            expanded.unique("PersonID", keep="last", maintain_order=True)
            .sort("PersonID")
            .select(
                *[_log1p(g).mean().alias(f"{g}_mean") for g in ROLE_GROUPS],
                *[_log1p(g).std(ddof=1).alias(f"{g}_sd") for g in ROLE_GROUPS],
            )
        )
    population = expanded.unique(["PersonID", "_year"]).sort(["PersonID", "_year"])
    # One pass per year rather than the sum-of-squares formula: no cancellation error.
    return pl.concat(
        [
            population.filter(pl.col("_year") <= year).select(
                pl.lit(year, dtype=pl.Int64).alias("_year"),
                pl.len().alias("_n"),
                *[_log1p(g).mean().alias(f"{g}_mean") for g in ROLE_GROUPS],
                *[_log1p(g).std(ddof=1).alias(f"{g}_sd") for g in ROLE_GROUPS],
            )
            for year in sorted(population["_year"].unique().to_list())
        ]
    )


def experience_index(
    expanded: pl.DataFrame,
    parameters: pl.DataFrame,
    rules: PanelRules,
    *,
    timed: bool,
    keep_counts: bool = False,
) -> pl.DataFrame:
    """Add the experience index and drop what was only needed to compute it.

    The index is the mean of the three standardised counts. The counts are
    compressed by a logarithm first, because a handful of people hold hundreds of
    roles and without it they would set the scale for everyone.

    :param expanded: Output of :func:`attach_person_attributes`.
    :param parameters: Output of :func:`experience_parameters`.
    :param rules: Domain rules; the name-degree flags are dropped here.
    :param timed: Whether the parameters are per year.
    :param keep_counts: Keep the three role counts beside the index.
    :return: The rows, with ``WorkExperienceIndex`` and the education columns.
    :raises ValueError: If a row falls in a year with no parameters.
    """
    if timed:
        expanded = expanded.join(parameters.drop("_n"), on="_year", how="left")
        missing = expanded.select(pl.col(PARAMETER_COLUMNS[0]).is_null().sum()).item()
        if missing:
            raise ValueError(f"{missing} rows fall in a year with no parameters")
        index = pl.mean_horizontal(
            [(_log1p(g) - pl.col(f"{g}_mean")) / pl.col(f"{g}_sd") for g in ROLE_GROUPS]
        )
    else:
        index = pl.mean_horizontal(
            [
                (_log1p(g) - parameters[f"{g}_mean"][0]) / parameters[f"{g}_sd"][0]
                for g in ROLE_GROUPS
            ]
        )
    spent = [
        "_row",
        "_year",
        *([] if keep_counts else ROLE_GROUPS),
        *rules.name_degree_patterns,
        *[c for c in ("experience_year", "education_year") if c in expanded.columns],
        *[c for c in PARAMETER_COLUMNS if c in expanded.columns],
    ]
    return expanded.with_columns(index.alias("WorkExperienceIndex")).drop(spent)


def experience_at(
    rows: pl.DataFrame,
    experience: pl.DataFrame,
    education: pl.DataFrame,
    name_flags: pl.DataFrame,
    rules: PanelRules,
    *,
    timed: bool = True,
    year_col: str = "year",
    population: pl.DataFrame | None = None,
    keep_counts: bool = False,
) -> pl.DataFrame:
    """Experience index and education of each (person, year) row, in one call.

    :param rows: One row per (person, year), with ``PersonID`` and ``year_col``.
    :param experience: Output of ``people.experience_events``.
    :param education: Output of ``people.education_by_year``.
    :param name_flags: Output of :func:`name_degree_flags`.
    :param rules: Domain rules.
    :param timed: As-of joins and per-year parameters (``True``) or snapshot.
    :param year_col: Column of ``rows`` holding the as-of year.
    :param population: Rows (``PersonID``, ``year_col``) that define the scale of
        the index; by default ``rows`` themselves. With ``timed`` on it must cover
        every year that appears in ``rows``, otherwise those rows have no parameters.
    :param keep_counts: Keep the three role counts beside the index.
    :return: ``rows`` with ``WorkExperienceIndex`` and the education columns.
    """
    attached = attach_person_attributes(
        rows, experience, education, name_flags, rules, timed=timed, year_col=year_col
    )
    scale = (
        attached
        if population is None
        else attach_person_attributes(
            population, experience, education, name_flags, rules, timed=timed, year_col=year_col
        )
    )
    parameters = experience_parameters(scale, timed=timed)
    return experience_index(attached, parameters, rules, timed=timed, keep_counts=keep_counts)
