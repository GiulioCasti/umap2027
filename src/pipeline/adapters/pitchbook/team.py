# Copied from tail-unica/the-future-is-not-a-feature, src/panel/team.py
# Adapted for this pipeline: only experience_parameters kept (with _log1p and PARAMETER_COLUMNS);
# the experience index itself is computed in startups.experience_index.
"""PitchBook adapter: the scale of the experience index.

The experience index of the panel project is the mean over the three role groups
of log(1 + count), standardised. :func:`experience_parameters` gives the mean and
standard deviation of each group, per year over an expanding window (``timed``) so
that the scale of a year never depends on later years.
"""

from __future__ import annotations

import polars as pl

from pipeline.adapters.pitchbook.people import ROLE_GROUPS

#: Mean and standard deviation of each role group, the parameters the experience
#: index is standardised with.
PARAMETER_COLUMNS = [f"{g}_{s}" for g in ROLE_GROUPS for s in ("mean", "sd")]


def _log1p(group: str) -> pl.Expr:
    """The log of one plus a count, which is what gets standardised.

    :param group: Name of the role-group column.
    :return: The expression.
    """
    return (pl.col(group) + 1).log()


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

    :param expanded: (person, year) rows with the counts of the role groups (``PersonID``, ``_year``, groups).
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
