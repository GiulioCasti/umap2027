# Copied from tail-unica/the-future-is-not-a-feature, src/panel/people.py
# Adapted for this pipeline: only fund_affiliations kept, extracted from experience_events.
"""PitchBook adapter: the year a person became affiliated with a fund.

``fund_affiliations`` dates a fund affiliation by the later of the fund's vintage and
the person's arrival at the firm that manages it.
"""

from __future__ import annotations

import polars as pl

from pipeline.common.expressions import MISSING_TOKENS, nullify, parse_date
from pipeline.common.io import read_raw
from pipeline.config import PanelConfig

_year_of = lambda column: parse_date(pl.col(column)).dt.year()  # noqa: E731


def _read_people_table(cfg: PanelConfig, ids: pl.DataFrame, table: str, columns: list[str]) -> pl.DataFrame:
    """Read a person detail table, restricted to the people in ``ids``."""
    return nullify(read_raw(cfg, table, columns), MISSING_TOKENS).join(ids, on="PersonID", how="semi")


def fund_affiliations(cfg: PanelConfig, people: pl.DataFrame) -> pl.DataFrame:
    """The year each person became affiliated with each fund.

    A fund has no declared date: the affiliation cannot precede either the fund's
    vintage or the person's arrival at the firm that manages it, so the later of
    the two is used. The arrival is the person's oldest dated position at that
    firm. With only one of the two known, that one is used; with neither, the
    year is null.

    :param cfg: Pipeline paths.
    :param people: Frame carrying the ``PersonID`` to cover.
    :return: One row per row of ``PersonAffiliatedFundRelation``, with
        ``Vintage``, ``Arrival`` and ``AffiliationYear``.
    """
    ids = people.select("PersonID").unique()
    positions = _read_people_table(cfg, ids, "PersonPositionRelation", ["PersonID", "EntityID", "StartDate"])
    funds = _read_people_table(cfg, ids, "PersonAffiliatedFundRelation", ["PersonID", "FundID", "InvestorID"])
    arrival = (
        positions.with_columns(_year_of("StartDate").alias("Arrival"))
        .group_by("PersonID", "EntityID")
        .agg(pl.col("Arrival").min())
    )
    return (
        funds.join(
            nullify(read_raw(cfg, "Fund", ["FundID", "Vintage"]), MISSING_TOKENS).with_columns(
                pl.col("Vintage").cast(pl.Int64, strict=False)
            ),
            on="FundID",
            how="left",
        )
        .join(arrival, left_on=["PersonID", "InvestorID"], right_on=["PersonID", "EntityID"], how="left")
        # max_horizontal ignores nulls: with only one of the two it takes that one.
        .with_columns(pl.max_horizontal("Vintage", "Arrival").alias("AffiliationYear"))
    )
