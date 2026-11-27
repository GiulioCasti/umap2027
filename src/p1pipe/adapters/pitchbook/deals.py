# Copied from tail-unica/the-future-is-not-a-feature, src/panel/deals.py
# Adapted for the P1 pipeline (UMAP 2027): panel aggregations removed; read_deals reads Company directly; repair steps as a parameter; companies_losing_rounds works on DealDate.
"""PitchBook adapter: the funding rounds, and who put the money in.

Reads the rounds, repairs the dates that can be repaired without looking at an
outcome, and describes each investor participation with the investor's measures as
of the year of the round (``timed=True``). An unknown amount stays null, never zero.
"""

from __future__ import annotations

from collections.abc import Collection

import polars as pl

from p1pipe.config import PanelConfig, PanelRules
from p1pipe.common.expressions import MISSING_TOKENS, nullify, parse_date
from p1pipe.common.io import read_raw, to_num

#: The deal columns read for the P1 pipeline.
DEAL_COLUMNS = [
    "CompanyID",
    "DealID",
    "DealNo",
    "DealDate",
    "DealType",
    "DealStatus",
    "DealSize",
]

#: Company columns the repair of the dates needs. ``OwnershipStatus`` and its date
#: are read only by steps 1-2 of :func:`repair_deal_dates`, which the P1 pipeline
#: keeps off, and the repair drops them in any case.
COMPANY_REPAIR_COLUMNS = ["CompanyID", "YearFounded", "OwnershipStatus", "OwnershipStatusDate"]

#: The two quantities read off an investor, and both describe the *investor* and
#: not the round: how many investments it has made, and the median size of the
#: rounds it takes part in. Together they say how large and how active whoever
#: puts the money in is.
INVESTOR_MEASURES = ["TotalInvestments", "MedianRoundAmount"]


def investor_participations(cfg: PanelConfig, rules: PanelRules, *, timed: bool) -> pl.DataFrame:
    """One row per participation of an investor in a round.

    With ``timed`` off the two measures are the ones the source declares, that is
    a snapshot at extraction time: the row of 2012 carries the number of
    investments that fund had made by the day of the download. With ``timed`` on
    they are rebuilt year by year from the dated rounds, and each participation
    takes the values its investor had in the year of its own round. The price of
    the second is that the extraction only holds the rounds of the companies in
    the sample, so the large funds come out smaller than they are.

    :param cfg: Pipeline paths.
    :param rules: Domain rules; the investor categories are read.
    :param timed: Whether to rebuild the measures year by year.
    :return: One row per (round, investor), with the investor's category.
    """
    columns = ["DealID", "InvestorID", "InvestorStatus", "IsLeadInvestor"]
    participations = nullify(read_raw(cfg, "DealInvestorRelation", columns), MISSING_TOKENS)
    investors = nullify(
        read_raw(cfg, "Investor", ["InvestorID", "PrimaryInvestorType", *INVESTOR_MEASURES]),
        MISSING_TOKENS,
    ).with_columns(to_num(c) for c in INVESTOR_MEASURES)
    participations = participations.join(investors, on="InvestorID", how="left").with_columns(
        pl.col("PrimaryInvestorType")
        .replace_strict(rules.investor_categories, default="Other")
        .alias("InvestorCategory")
    )
    if not timed:
        return participations

    dated = (
        nullify(read_raw(cfg, "Deal", ["DealID", "DealDate", "DealSize"]), MISSING_TOKENS)
        .with_columns(parse_date(pl.col("DealDate")).dt.year().alias("year"), to_num("DealSize"))
        .drop_nulls("year")
    )
    history = nullify(
        read_raw(cfg, "DealInvestorRelation", ["DealID", "InvestorID"]), MISSING_TOKENS
    ).join(dated.select("DealID", "year", "DealSize"), on="DealID", how="inner")
    # For each (investor, year in which it invested), the values cumulated up to
    # and including that year. The median size stands in for the declared measure,
    # which is the closest thing the extraction can rebuild.
    cumulated = (
        history.select("InvestorID", "year")
        .unique()
        .join(
            history.select("InvestorID", pl.col("year").alias("_deal_year"), "DealSize"),
            on="InvestorID",
        )
        .filter(pl.col("_deal_year") <= pl.col("year"))
        .group_by("InvestorID", "year")
        .agg(
            pl.len().cast(pl.Float64).alias("TotalInvestments"),
            pl.col("DealSize").median().alias("MedianRoundAmount"),
        )
    )
    base = participations.drop(*INVESTOR_MEASURES).join(
        dated.select("DealID", pl.col("year").alias("_deal_year")), on="DealID", how="left"
    )
    with_year = (
        base.drop_nulls("_deal_year")
        .sort("_deal_year")
        .join_asof(
            cumulated.sort("year"),
            left_on="_deal_year",
            right_on="year",
            by="InvestorID",
            strategy="backward",
        )
        .drop("year")
    )
    # A participation in a round with no date has no year to refer to.
    without_year = base.filter(pl.col("_deal_year").is_null()).with_columns(
        *[pl.lit(None, dtype=pl.Float64).alias(c) for c in INVESTOR_MEASURES]
    )
    return pl.concat([with_year, without_year], how="diagonal_relaxed").drop("_deal_year")


def read_deals(cfg: PanelConfig) -> pl.DataFrame:
    """Read the rounds and attach what the repair of their dates will need.

    In the panel project the company columns came from the company registry; here
    they are read directly from ``Company.csv``.

    :param cfg: Pipeline paths.
    :return: One row per round, with the founding year and the ownership status.
    """
    deals = nullify(read_raw(cfg, "Deal", DEAL_COLUMNS), MISSING_TOKENS).with_columns(
        pl.col("DealNo").cast(pl.Int64, strict=False),
        parse_date(pl.col("DealDate")).alias("DealDate"),
        to_num("DealSize"),
    )
    companies = nullify(
        read_raw(cfg, "Company", COMPANY_REPAIR_COLUMNS), MISSING_TOKENS
    ).with_columns(
        pl.col("YearFounded").cast(pl.Int64, strict=False),
        parse_date(pl.col("OwnershipStatusDate")).alias("OwnershipStatusDate"),
    )
    return deals.join(companies, on="CompanyID", how="left")


def repair_deal_dates(
    deals: pl.DataFrame,
    rules: PanelRules,
    *,
    steps: Collection[int] = (4,),
    min_founding_year: int | None = None,
) -> pl.DataFrame:
    """Give a date to the rounds that carry none, in up to four steps.

    1. A bankruptcy round in a company that is out of business takes the date of
       the ownership change.
    2. An acquisition in a company that was acquired takes the same.
    3. The **first** round, if it is of an initial kind, goes to the founding year.
       It is a strong assumption, since it flattens those rounds onto age zero.
    4. Rounds with no date **between two dated ones** are spread evenly over the
       gap, in the order the round numbers give. The nearest dated round before and
       after is used, not merely the adjacent row, so the step also works when two
       or more undated rounds follow one another.

    The bounds of the fourth step are always real rounds: the founding year and the
    company's last year are not used, so a round with no dated round beside it
    keeps no date.

    P1 pipeline: only the steps in ``steps`` run. Step 4 always; step 3 only in the
    lenient variant; steps 1-2 never, because they take the date of an outcome
    (bankruptcy, acquisition). The optional founding-year filter sits between the
    second step and the third, as in the panel project.

    :param deals: Output of :func:`read_deals`.
    :param rules: Domain rules; the ``date_repair`` block is read.
    :param steps: Which of the four steps to run.
    :param min_founding_year: Oldest founding year admitted, inclusive; ``None``
        keeps every round.
    :return: One row per round, with the columns of the repair gone.
    """
    unknown = set(steps) - {1, 2, 3, 4}
    if unknown:
        raise ValueError(f"unknown repair steps: {sorted(unknown)}")
    repair = rules.date_repair
    status_date = pl.col("OwnershipStatusDate")
    missing = pl.col("DealDate").is_null()

    if 1 in steps:
        deals = deals.with_columns(
            pl.when(
                missing
                & pl.col("DealType").is_in(repair["bankruptcy_types"])
                & (pl.col("OwnershipStatus") == repair["out_of_business_status"])
                & status_date.is_not_null()
            )
            .then(status_date)
            .otherwise(pl.col("DealDate"))
            .alias("DealDate")
        )
    if 2 in steps:
        deals = deals.with_columns(
            pl.when(
                missing
                & (pl.col("DealType") == repair["acquisition_type"])
                & pl.col("OwnershipStatus").is_in(repair["acquired_status"])
                & status_date.is_not_null()
            )
            .then(status_date)
            .otherwise(pl.col("DealDate"))
            .alias("DealDate")
        )

    if min_founding_year is not None:
        deals = deals.filter(pl.col("YearFounded") >= min_founding_year)

    if 3 in steps:
        deals = deals.with_columns(
            pl.when(
                missing
                & pl.col("DealType").is_in(repair["first_round_types"])
                & (pl.col("DealNo") == 1)
                & pl.col("YearFounded").is_not_null()
            )
            .then(pl.date(pl.col("YearFounded"), 1, 1))
            .otherwise(pl.col("DealDate"))
            .alias("DealDate")
        )

    if 4 in steps:
        deals = deals.sort(["CompanyID", "DealNo"]).with_columns(
            pl.col("DealDate").dt.year().alias("_year")
        )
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
        step = (pl.col("_after") - pl.col("_before")) * pl.col("_position") / (
            pl.col("_how_many") + 1
        )
        estimate = (pl.col("_before") + step + 0.5).floor().cast(pl.Int64)
        deals = deals.with_columns(
            pl.when(undated & pl.col("_before").is_not_null() & pl.col("_after").is_not_null())
            .then(pl.date(estimate, 1, 1))
            .otherwise(pl.col("DealDate"))
            .alias("DealDate")
        ).drop("_year", "_before", "_after", "_gap", "_position", "_how_many")

    return deals.drop("OwnershipStatus", "OwnershipStatusDate")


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
            (undated & pl.col("DealType").is_in(rules.venture_types))
            .sum()
            .alias("venture_rounds_without_date"),
        )
        .filter(pl.col("rounds_without_date") > 0)
        .with_columns((pl.col("rounds_without_date") == pl.col("rounds")).alias("loses_all"))
        .sort("CompanyID")
    )


