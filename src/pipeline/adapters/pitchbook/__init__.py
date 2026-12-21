"""PitchBook adapter (step 1): the raw CSVs -> the common schema of :mod:`pipeline.schema`.

The only module, with its submodules, that knows the PitchBook tables. Options
live under ``pitchbook:`` in ``config/pipeline.yaml``.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from pipeline import schema
from pipeline.adapters.pitchbook import deals as _deals
from pipeline.adapters.pitchbook import people as _people
from pipeline.adapters.pitchbook import startups as _startups
from pipeline.common.expressions import MISSING_TOKENS, nullify, parse_date
from pipeline.common.io import read_raw, to_num
from pipeline.config import PanelConfig, PanelRules, load_rules, panel_config


def _read(cfg: PanelConfig, table: str, columns: list[str]) -> pl.DataFrame:
    return nullify(read_raw(cfg, table, columns), MISSING_TOKENS)


def setup(pipeline: dict[str, Any]) -> tuple[PanelConfig, PanelRules, dict[str, Any]]:
    return panel_config(pipeline), load_rules(), pipeline["pitchbook"]


# --------------------------------------------------------------------------- rounds


def repair_dates(raw: pl.DataFrame) -> pl.DataFrame:
    """The deals of :func:`deals.read_deals` after the date repair (:func:`deals.repair_deal_dates`),
    with ``_declared`` = the date as read."""
    return _deals.repair_deal_dates(raw).join(raw.select("DealID", pl.col("DealDate").alias("_declared")), on="DealID")


def deals_with_dates(cfg: PanelConfig) -> pl.DataFrame:
    """Every deal after the date repair: :func:`deals.read_deals` then :func:`repair_dates`."""
    return repair_dates(_deals.read_deals(cfg))


def _vc(deals: pl.DataFrame, options: dict[str, Any]) -> pl.DataFrame:
    return deals.filter(pl.col("DealType").is_in(list(options["round_types"])), pl.col("DealStatus") == "Completed")


def build_rounds(deals: pl.DataFrame, options: dict[str, Any]) -> pl.DataFrame:
    """Completed VC rounds with a date (declared or repaired)."""
    return _round_rows(_vc(deals, options), options)


def build_uncompleted_rounds(deals: pl.DataFrame, rounds: pl.DataFrame, options: dict[str, Any]) -> pl.DataFrame:
    """The VC rounds that never closed and were open in a known quarter (table ``uncompleted_rounds``):
    ``DealStatus`` in ``uncompleted_statuses``, whose ``DealDate`` is when the round was in talks or announced.

    Out: no declared date, or 1 January (the quarter is not known); no amount (it is missing far more often than
    in the completed rounds, so a model could read it as "never chosen"); the company has a completed round
    (``rounds``) in the same quarter (most likely the same raise).
    """
    rows = deals.filter(
        pl.col("DealType").is_in(list(options["round_types"])),
        pl.col("DealStatus").is_in(options["uncompleted_statuses"]),
    )
    closed = rounds.filter(pl.col("date_quality") == "declared")
    return (
        _round_rows(rows, options)
        .filter((pl.col("date_quality") == "declared") & pl.col("amount").is_not_null())
        .join(closed, on=["company_id", "quarter"], how="anti")
        .sort("date", "round_id")
    )


def build_uncompleted_people(cfg: PanelConfig, uncompleted: pl.DataFrame, people: pl.DataFrame) -> pl.DataFrame:
    """The people of ``people`` linked to an uncompleted round (table ``uncompleted_people``)."""
    return (
        _read(cfg, "PersonAffiliatedDealRelation", ["PersonID", "DealID"])
        .select(pl.col("PersonID").alias("person_id"), pl.col("DealID").alias("round_id"))
        .unique()
        .join(uncompleted, on="round_id", how="semi")
        .join(people, on="person_id", how="semi")
        .sort("person_id", "round_id")
    )


def _round_rows(deals: pl.DataFrame, options: dict[str, Any]) -> pl.DataFrame:
    """The dated ``deals`` in the columns of ``schema.SCHEMA["rounds"]``."""
    date = pl.col("DealDate")
    return (
        deals.drop_nulls("DealDate")
        .select(
            pl.col("DealID").alias("round_id"),
            pl.col("CompanyID").alias("company_id"),
            date.alias("date"),
            schema.quarter_of(date).alias("quarter"),
            pl.col("DealType").replace_strict(options["round_types"]).alias("stage"),
            pl.col("DealSize").alias("amount"),  # to_num in read_deals: unknown -> null
            pl.when(pl.col("_declared").is_null())
            .then(pl.lit("repaired"))
            .when((date.dt.month() == 1) & (date.dt.day() == 1))
            .then(pl.lit("jan1"))
            .otherwise(pl.lit("declared"))
            .alias("date_quality"),
        )
        .sort("date", "round_id")
    )


def build_companies(cfg: PanelConfig, company_ids: pl.Series) -> pl.DataFrame:
    """The companies with at least one round."""
    comp = _read(
        cfg,
        "Company",
        [
            "CompanyID",
            "PrimaryIndustrySector",
            "PrimaryIndustryGroup",
            "PrimaryIndustryCode",
            "HQCountry",
            "YearFounded",
        ],
    ).filter(pl.col("CompanyID").is_in(company_ids.implode()))
    verticals = (
        _read(cfg, "CompanyVerticalRelation", ["CompanyID", "Vertical"])
        .drop_nulls()
        .group_by("CompanyID")
        .agg(pl.col("Vertical").unique().sort().alias("verticals"))
    )
    out = comp.join(verticals, on="CompanyID", how="left").with_columns(
        pl.col("verticals").fill_null(pl.lit([], dtype=pl.List(pl.String)))
    )
    return out.select(
        pl.col("CompanyID").alias("company_id"),
        pl.col("PrimaryIndustrySector").alias("sector"),
        pl.col("PrimaryIndustryGroup").alias("industry_group"),
        pl.col("PrimaryIndustryCode").alias("industry_code"),
        "verticals",
        pl.col("HQCountry").alias("country"),
        pl.col("YearFounded").cast(pl.Int64, strict=False).alias("year_founded"),
    )


# --------------------------------------------------------------------------- people


#: An organised group of angels (``PrimaryInvestorType``); ``angel_group`` decides its role.
ANGEL_GROUP_TYPE = "Angel Group"


def person_deal_rows(cfg: PanelConfig, deals: pl.DataFrame, options: dict[str, Any]) -> pl.DataFrame:
    """Every PersonAffiliatedDealRelation row on ``deals`` (one ``DealID`` column),
    with the represented entity's type and two flags. No filter applied.

    - ``via_group``: the entity is a group of angels and ``angel_group: network``:
      the person invests on their own account and the group is a co-investor.
    - ``is_angel``: the entity's type is in ``angel_types``, or ``via_group``.
    """
    if options["angel_group"] not in ("network", "org"):
        raise ValueError("pitchbook.angel_group must be network or org")
    investors = _read(cfg, "Investor", ["InvestorID", "PrimaryInvestorType"])
    return (
        _read(cfg, "PersonAffiliatedDealRelation", ["PersonID", "DealID", "RepresentingID", "RepresentingEntityName"])
        .join(deals.select("DealID").unique(), on="DealID")
        .join(investors.rename({"InvestorID": "RepresentingID"}), on="RepresentingID", how="left")
        .with_columns(
            pl.col("RepresentingID").is_in(investors["InvestorID"].implode()).alias("in_investor"),
            ((pl.col("PrimaryInvestorType") == ANGEL_GROUP_TYPE) & (options["angel_group"] == "network"))
            .fill_null(False)
            .alias("via_group"),
        )
        .with_columns(
            (pl.col("PrimaryInvestorType").is_in(options["angel_types"]).fill_null(False) | pl.col("via_group")).alias(
                "is_angel"
            )
        )
    )


def one_entity_per_round(cfg: PanelConfig, rows: pl.DataFrame, rounds: pl.DataFrame) -> pl.DataFrame:
    """A person representing two or more entities in one round keeps one row, the first by:

    1. an institution before an angel (an angel row next to an institutional one is a
       personal co-investment: the choice is the institution's);
    2. a declared position of the person at the entity (PersonPositionRelation), started
       in a year before the round's and not ended before it;
    3. the entity the person represented most often in their earlier rounds;
    4. the entity that led the round;
    5. the entity with most investments in earlier VC rounds;
    6. the lowest entity id (only so that the choice is repeatable).

    Every criterion reads only what is dated before the round, or the round itself.
    """
    key = ["PersonID", "DealID"]
    tied = rows.filter(pl.len().over(key) > 1)
    if tied.is_empty():
        return rows
    year = pl.col("date").dt.year()
    positions = (
        _read(cfg, "PersonPositionRelation", ["PersonID", "EntityID", "StartDate", "EndDate"])
        .join(tied.select("PersonID").unique(), on="PersonID", how="semi")
        .select(
            "PersonID",
            pl.col("EntityID").alias("RepresentingID"),
            _people._year_of("StartDate").alias("_start"),
            _people._year_of("EndDate").alias("_end"),
        )
    )
    has_position = (
        tied.select(*key, "RepresentingID", "date")
        .join(positions, on=["PersonID", "RepresentingID"])
        .filter(pl.col("_start") < year, pl.col("_end").is_null() | (pl.col("_end") >= year))
        .select(*key, "RepresentingID")
        .unique()
        .with_columns(pl.lit(True).alias("_position"))
    )
    earlier_rounds = (
        tied.select(*key, "RepresentingID", "date")
        .join(
            rows.select(
                "PersonID", "RepresentingID", pl.col("DealID").alias("_other"), pl.col("date").alias("_other_date")
            ),
            on=["PersonID", "RepresentingID"],
        )
        .filter(pl.col("_other_date") < pl.col("date"))
        .group_by(*key, "RepresentingID")
        .agg(pl.col("_other").n_unique().alias("_earlier"))
    )
    investments = (
        _read(cfg, "DealInvestorRelation", ["DealID", "InvestorID"])
        .unique()
        .join(rounds.select(pl.col("round_id").alias("DealID"), pl.col("date").alias("_other_date")), on="DealID")
        .select(pl.col("InvestorID").alias("RepresentingID"), "_other_date")
    )
    earlier_investments = (
        tied.select(*key, "RepresentingID", "date")
        .join(investments, on="RepresentingID")
        .filter(pl.col("_other_date") < pl.col("date"))
        .group_by(*key, "RepresentingID")
        .agg(pl.len().alias("_investments"))
    )
    chosen = (
        tied.join(has_position, on=[*key, "RepresentingID"], how="left")
        .join(earlier_rounds, on=[*key, "RepresentingID"], how="left")
        .join(earlier_investments, on=[*key, "RepresentingID"], how="left")
        .with_columns(
            pl.col("_position").fill_null(False), pl.col("_earlier").fill_null(0), pl.col("_investments").fill_null(0)
        )
        .sort(
            *key,
            "is_angel",
            "_position",
            "_earlier",
            "is_lead",
            "_investments",
            "RepresentingID",
            descending=[False, False, False, True, True, True, True, False],
        )
        .unique(key, keep="first")
    )
    return pl.concat([rows.filter(pl.len().over(key) == 1), chosen.select(rows.columns)])


def investor_rows(cfg: PanelConfig, rows: pl.DataFrame, rounds: pl.DataFrame) -> pl.DataFrame:
    """The rows of :func:`person_deal_rows` whose entity is in ``Investor`` (angels
    included: an angel entity is an Investor; law firms and advisors out), with the
    round's ``date`` and ``is_lead``.

    ``is_lead``: the represented entity was lead investor of the round
    (``DealInvestorRelation.IsLeadInvestor``). ``LeadPartnerID`` is not used: it is
    the investor's referent on the deal, the same link as this table, not who led.
    """
    lead = (
        _read(cfg, "DealInvestorRelation", ["DealID", "InvestorID", "IsLeadInvestor"])
        .group_by("DealID", "InvestorID")
        .agg((pl.col("IsLeadInvestor") == "Yes").any().alias("is_lead"))
    )
    return (
        rows.filter("in_investor")
        .join(rounds.select(pl.col("round_id").alias("DealID"), "date"), on="DealID")
        .join(lead, left_on=["DealID", "RepresentingID"], right_on=["DealID", "InvestorID"], how="left")
        .with_columns(pl.col("is_lead").fill_null(False))  # entity with no DealInvestorRelation row: not lead
    )


def to_person_rounds(unique: pl.DataFrame) -> pl.DataFrame:
    """The rows of :func:`one_entity_per_round` as the ``person_rounds`` table.

    ``entity_id`` = the represented entity, null through a group of angels
    (``via_group``: own account, the group stays a co-investor); ``org_id`` = the
    same, null on an angel row (an angel has no fund).
    """
    return unique.select(
        pl.col("PersonID").alias("person_id"),
        pl.col("DealID").alias("round_id"),
        "date",
        # through a group (via_group): own account, no represented entity; the group stays a co-investor
        pl.when(~pl.col("via_group")).then(pl.col("RepresentingID")).alias("entity_id"),
        pl.when(~pl.col("is_angel")).then(pl.col("RepresentingID")).alias("org_id"),
        "is_angel",
        "is_lead",
    ).sort("person_id", "date", "round_id")


def build_person_rounds(cfg: PanelConfig, rounds: pl.DataFrame, options: dict[str, Any]) -> tuple[pl.DataFrame, int]:
    """People in rounds: :func:`person_deal_rows`, :func:`investor_rows`,
    :func:`one_entity_per_round`, :func:`to_person_rounds`. Returns the table and how
    many duplicated (person, round) rows were dropped.
    """
    rows = investor_rows(cfg, person_deal_rows(cfg, rounds.select(pl.col("round_id").alias("DealID")), options), rounds)
    unique = one_entity_per_round(cfg, rows, rounds)
    return to_person_rounds(unique), rows.height - unique.height


def build_people(person_rounds: pl.DataFrame) -> pl.DataFrame:
    """One row per person in ``person_rounds``: how many rounds as angel, how many for an org."""
    return (
        person_rounds.group_by("person_id")
        .agg(
            pl.col("is_angel").sum().cast(pl.Int64).alias("n_angel_rounds"),
            (~pl.col("is_angel")).sum().cast(pl.Int64).alias("n_other_rounds"),
        )
        .sort("person_id")
    )


def build_org_rounds(cfg: PanelConfig, rounds: pl.DataFrame) -> pl.DataFrame:
    """Investors in rounds, one row per (investor, round); the source has one per fund used."""
    return (
        _read(cfg, "DealInvestorRelation", ["DealID", "InvestorID", "InvestorFundID", "IsLeadInvestor"])
        .drop_nulls("InvestorID")
        .join(rounds.select("round_id", "date"), left_on="DealID", right_on="round_id")
        .group_by("InvestorID", "DealID", "date")
        .agg(
            pl.col("InvestorFundID").drop_nulls().unique().sort().alias("fund_ids"),
            (pl.col("IsLeadInvestor") == "Yes").any().alias("is_lead"),
        )
        .select(pl.col("InvestorID").alias("org_id"), pl.col("DealID").alias("round_id"), "date", "fund_ids", "is_lead")
        .sort("org_id", "date", "round_id")
    )


def build_orgs(cfg: PanelConfig, rules: PanelRules, org_ids: pl.Series) -> pl.DataFrame:
    """Every investor that appears in a round. Ids missing from ``Investor`` keep null type."""
    investors = _read(cfg, "Investor", ["InvestorID", "PrimaryInvestorType", "YearFounded"])
    return (
        pl.DataFrame({"org_id": org_ids.unique().sort()})
        .join(investors.rename({"InvestorID": "org_id"}), on="org_id", how="left")
        .select(
            "org_id",
            pl.col("PrimaryInvestorType").alias("org_type"),
            pl.col("PrimaryInvestorType")
            .replace_strict(rules.investor_categories, default="Other")
            .alias("org_category"),
            pl.col("YearFounded").cast(pl.Int64, strict=False).alias("year_founded"),
        )
    )


def build_affiliations(cfg: PanelConfig, people: pl.DataFrame, orgs: pl.DataFrame) -> pl.DataFrame:
    """Positions held at an org (declared start/end) and fund affiliations
    (:func:`people.fund_affiliations`: later of vintage and arrival).

    Affiliations read off the deals are not materialised: they are
    ``person_rounds`` filtered by date < t. ``IsCurrent`` is never read.
    """
    ids = people.select(pl.col("person_id").alias("PersonID"))
    org_ids = orgs["org_id"].implode()
    positions = (
        _read(cfg, "PersonPositionRelation", ["PersonID", "EntityID", "StartDate", "EndDate", "PositionLevel"])
        .join(ids, on="PersonID", how="semi")
        .filter(pl.col("EntityID").is_in(org_ids))
        .select(
            pl.col("PersonID").alias("person_id"),
            pl.col("EntityID").alias("org_id"),
            _people._year_of("StartDate").cast(pl.Int64).alias("start_year"),
            _people._year_of("EndDate").cast(pl.Int64).alias("end_year"),
            pl.col("PositionLevel").alias("role"),
        )
        .with_columns(
            pl.when(pl.col("start_year").is_null())
            .then(pl.lit("undated"))
            .otherwise(pl.lit("declared"))
            .alias("date_quality")
        )
    )
    funds = (
        _people.fund_affiliations(cfg, ids)
        .filter(pl.col("InvestorID").is_in(org_ids))
        .select(
            pl.col("PersonID").alias("person_id"),
            pl.col("InvestorID").alias("org_id"),
            pl.col("AffiliationYear").cast(pl.Int64).alias("start_year"),
            pl.lit(None, dtype=pl.Int64).alias("end_year"),
            pl.lit(None, dtype=pl.String).alias("role"),
        )
        .with_columns(
            pl.when(pl.col("start_year").is_null())
            .then(pl.lit("undated"))
            .otherwise(pl.lit("fund"))
            .alias("date_quality")
        )
        .select("person_id", "org_id", "start_year", "end_year", "date_quality", "role")
    )
    return pl.concat([positions.select(funds.columns), funds]).sort(
        "person_id", "org_id", "start_year", nulls_last=True
    )


def build_org_years(cfg: PanelConfig, orgs: pl.DataFrame) -> pl.DataFrame:
    """Size of each org year by year: one row per (org, year in which it invested), with the number of its
    investments and the median amount of its rounds up to and including that year.

    Every dated completed deal of the extraction counts, not only the VC rounds, with the date as declared (no
    repair); an investor in a round through two funds counts twice (one row of ``DealInvestorRelation`` each).
    The measures ``Investor`` declares are snapshots at extraction time and are never read. The extraction only
    holds the rounds of the companies in the sample, so the large funds come out smaller than they are.
    """
    dated = (
        _read(cfg, "Deal", ["DealID", "DealDate", "DealSize", "DealStatus"])
        .filter(pl.col("DealStatus") == "Completed")  # no one invested in a deal that never closed
        .select("DealID", parse_date(pl.col("DealDate")).dt.year().cast(pl.Int64).alias("year"), to_num("DealSize"))
        .drop_nulls("year")
    )
    history = (
        _read(cfg, "DealInvestorRelation", ["DealID", "InvestorID"])
        .filter(pl.col("InvestorID").is_in(orgs["org_id"].implode()))
        .join(dated, on="DealID")
        .select(pl.col("InvestorID").alias("org_id"), "year", "DealSize")
    )
    return (
        history.select("org_id", "year")
        .unique()
        .join(history.rename({"year": "_deal_year"}), on="org_id")
        .filter(pl.col("_deal_year") <= pl.col("year"))
        .group_by("org_id", "year")
        .agg(pl.len().cast(pl.Int64).alias("n_investments"), pl.col("DealSize").median().alias("median_round_amount"))
        .sort("org_id", "year")
    )


# --------------------------------------------------------------------------- entry point


def load(pipeline: dict[str, Any]) -> dict[str, pl.DataFrame]:
    """Build and validate the common schema from the PitchBook CSVs.

    :param pipeline: Output of :func:`pipeline.config.load_pipeline_config`.
    :return: ``{table: frame}`` as :data:`pipeline.schema.SCHEMA`, plus two diagnostic
        frames prefixed with ``_``: ``_companies_losing_rounds`` and ``_report``.
    """
    cfg, rules, options = setup(pipeline)
    deals = deals_with_dates(cfg)
    rounds = build_rounds(deals, options)
    uncompleted = build_uncompleted_rounds(deals, rounds, options)
    candidates = pl.concat([rounds, uncompleted])
    person_rounds, duplicates = build_person_rounds(cfg, rounds, options)
    org_rounds = build_org_rounds(cfg, rounds)
    orgs = build_orgs(cfg, rules, pl.concat([org_rounds["org_id"], person_rounds["org_id"].drop_nulls()]))
    people = build_people(person_rounds)
    companies = build_companies(cfg, candidates["company_id"].unique())
    tables = {
        "rounds": rounds,
        "uncompleted_rounds": uncompleted,
        "uncompleted_people": build_uncompleted_people(cfg, uncompleted, people),
        "companies": companies,
        "people": people,
        "orgs": orgs,
        "person_rounds": person_rounds,
        "org_rounds": org_rounds,
        "affiliations": build_affiliations(cfg, people, orgs),
        "org_years": build_org_years(cfg, orgs),
        "startups": _startups.build_startups(cfg, candidates, companies, deals, options),
    }
    schema.validate(tables)
    tables["_companies_losing_rounds"] = _deals.companies_losing_rounds(deals, rules)
    tables["_report"] = pl.DataFrame({"item": ["duplicated person-round rows dropped"], "n": [duplicates]})
    return tables


def population_counts(pipeline: dict[str, Any]) -> pl.DataFrame:
    """From everyone in PersonAffiliatedDealRelation on a completed VC round (dated or
    not, advisors included) down to the people the pipeline keeps, one filter at a time."""
    cfg, _, options = setup(pipeline)
    deals = deals_with_dates(cfg)
    vc = _vc(deals, options).rename({"DealDate": "date"})
    rows = person_deal_rows(cfg, vc, options).join(vc.select("DealID", "date", "_declared"), on="DealID")
    kept = pl.col("in_investor")

    def n(df: pl.DataFrame) -> int:
        return df["PersonID"].n_unique()

    after_repair = rows.drop_nulls("date")
    steps = [
        ("on completed VC rounds, any date, any entity", n(rows)),
        ("on rounds with a declared date", n(rows.filter(pl.col("_declared").is_not_null()))),
        ("on rounds dated after the repair", n(after_repair)),
        ("... representing an Investor, angels included (kept)", n(after_repair.filter(kept))),
        ("... dropped: advisors / service providers", n(after_repair.filter(~kept))),
    ]
    return pl.DataFrame(steps, schema=["step", "people"], orient="row")


def angel_breakdown(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """People by how many of their rounds are angel rounds and how many are not."""
    p = tables["people"]
    angel, other = pl.col("n_angel_rounds") > 0, pl.col("n_other_rounds") > 0
    return pl.DataFrame(
        {
            "people": ["only angel rounds", "only rounds for an org", "both (mixed)"],
            "n": [p.filter(angel & ~other).height, p.filter(~angel & other).height, p.filter(angel & other).height],
        }
    )
