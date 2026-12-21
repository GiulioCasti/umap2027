# Copied from tail-unica/the-future-is-not-a-feature, src/panel/deals.py
# Adapted for this pipeline: panel aggregations and investor measures removed; repair_deal_dates keeps only the interpolation between dated rounds; companies_losing_rounds works on DealDate.
"""PitchBook adapter: the funding rounds and their dates.

Reads the rounds and repairs the dates that can be repaired without looking at an
outcome. An unknown amount stays null, never zero.
"""

from __future__ import annotations

import polars as pl

from pipeline.common.expressions import MISSING_TOKENS, nullify, parse_date
from pipeline.common.io import read_raw, to_num
from pipeline.config import PanelConfig, PanelRules

#: The deal columns read for this pipeline.
DEAL_COLUMNS = [
    "CompanyID",
    "DealID",
    "DealNo",
    "DealDate",
    "DealType",
    "DealStatus",
    "DealSize",
]


def read_deals(cfg: PanelConfig) -> pl.DataFrame:
    """Read the rounds, one row each, with their date, number and amount parsed.

    :param cfg: Pipeline paths.
    """
    return nullify(read_raw(cfg, "Deal", DEAL_COLUMNS), MISSING_TOKENS).with_columns(
        pl.col("DealNo").cast(pl.Int64, strict=False),
        parse_date(pl.col("DealDate")).alias("DealDate"),
        to_num("DealSize"),
    )


def repair_deal_dates(deals: pl.DataFrame) -> pl.DataFrame:
    """Give a date to the rounds that carry none, when they sit between two dated ones.

    Rounds with no date **between two dated ones** are spread evenly over the gap, in the
    order the round numbers give. The nearest dated round before and after is used, not
    merely the adjacent row, so it also works when two or more undated rounds follow one
    another.

    The bounds are always real rounds: a round with no dated round on both sides keeps no
    date. The founding year (which would flatten first rounds onto age zero) and the date of
    an outcome (bankruptcy, acquisition) are never used.

    :param deals: Output of :func:`read_deals`.
    :return: One row per round.
    """
    deals = deals.sort(["CompanyID", "DealNo"]).with_columns(pl.col("DealDate").dt.year().alias("_year"))
    undated = pl.col("_year").is_null()
    deals = deals.with_columns(
        # The nearest dated round before and after, skipping the undated ones.
        pl.col("_year").shift(1).forward_fill().over("CompanyID").alias("_before"),
        pl.col("_year").shift(-1).backward_fill().over("CompanyID").alias("_after"),
        # How many dated rounds precede this one: the undated rounds between the
        # same two dated ones share this value, hence the same interval.
        (~undated).cum_sum().over("CompanyID").alias("_gap"),
    )
    deals = deals.with_columns(
        undated.cum_sum().over(["CompanyID", "_gap"]).alias("_position"),
        undated.sum().over(["CompanyID", "_gap"]).alias("_how_many"),
    )
    # Evenly spaced inside the gap: L + (R - L) * i / (k + 1), rounded. With one
    # round in the gap it is the midpoint of the two bounds.
    step = (pl.col("_after") - pl.col("_before")) * pl.col("_position") / (pl.col("_how_many") + 1)
    estimate = (pl.col("_before") + step + 0.5).floor().cast(pl.Int64)
    return deals.with_columns(
        pl.when(undated & pl.col("_before").is_not_null() & pl.col("_after").is_not_null())
        .then(pl.date(estimate, 1, 1))
        .otherwise(pl.col("DealDate"))
        .alias("DealDate")
    ).drop("_year", "_before", "_after", "_gap", "_position", "_how_many")


def companies_losing_rounds(deals: pl.DataFrame, rules: PanelRules) -> pl.DataFrame:
    """Record which companies lose rounds because no date could be given to them.

    A round left without a date can be neither an event nor a candidate, and would
    disappear without a trace. The list is a check, reported beside the pipeline.

    :param deals: Output of :func:`repair_deal_dates`.
    :param rules: Domain rules; the venture types are read.
    :return: One row per company that loses at least one round.
    """
    undated = pl.col("DealDate").is_null()
    return (
        deals.group_by("CompanyID")
        .agg(
            pl.len().alias("rounds"),
            undated.sum().alias("rounds_without_date"),
            (undated & pl.col("DealType").is_in(rules.venture_types)).sum().alias("venture_rounds_without_date"),
        )
        .filter(pl.col("rounds_without_date") > 0)
        .with_columns((pl.col("rounds_without_date") == pl.col("rounds")).alias("loses_all"))
        .sort("CompanyID")
    )
