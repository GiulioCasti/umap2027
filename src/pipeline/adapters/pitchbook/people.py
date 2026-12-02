# Copied from tail-unica/the-future-is-not-a-feature, src/panel/people.py
# Adapted for this pipeline: board/team and education functions of the panel removed; kept experience_events and its check;
# fund_affiliations and role_events extracted from experience_events, year_rule (lenient = original cascade, strict = declared dates only) added.
"""PitchBook adapter: the people and their roles, year by year.

``role_events`` dates every role of a person (positions, board seats, advisory
roles, deals, fund affiliations): ``lenient`` with the cascade declared date ->
founding year of the entity -> first known year of the person -> year zero,
``strict`` with the declared date only. ``experience_events`` counts them year by
year. ``fund_affiliations`` dates a fund affiliation by the later of the fund's
vintage and the person's arrival at the firm that manages it.
"""

from __future__ import annotations

import polars as pl

from pipeline.common.expressions import MISSING_TOKENS, nullify, parse_date
from pipeline.common.io import read_raw, to_num
from pipeline.config import PanelConfig

#: The three groups of roles the experience index is built on, and the source
#: table each group is counted from.
ROLE_GROUPS = ["Positions", "Seats", "OtherRoles"]

#: Each counter of ``Person.csv``, the table that should reproduce it, and the
#: value of ``IsCurrent`` to count (``None`` counts every row).
ROLE_COUNTERS: dict[str, tuple[str, str | None]] = {
    "CurrentPositionsCount": ("PersonPositionRelation", "Yes"),
    "FormerPositionsCount": ("PersonPositionRelation", "No"),
    "CurrentBoardSeatsCount": ("PersonBoardSeatRelation", "Yes"),
    "FormerBoardSeatsCount": ("PersonBoardSeatRelation", "No"),
    "CurrentAdvisoryRolesCount": ("PersonAdvisoryRelation", "Yes"),
    "FormerAdvisoryRolesCount": ("PersonAdvisoryRelation", "No"),
    "AffiliatedDealsCount": ("PersonAffiliatedDealRelation", None),
    "NumberOfAffiliatedFunds": ("PersonAffiliatedFundRelation", None),
}

#: Which counters add up to which group.
COUNTERS_BY_GROUP: dict[str, list[str]] = {
    "Positions": ["CurrentPositionsCount", "FormerPositionsCount"],
    "Seats": ["CurrentBoardSeatsCount", "FormerBoardSeatsCount"],
    "OtherRoles": [
        "CurrentAdvisoryRolesCount",
        "FormerAdvisoryRolesCount",
        "AffiliatedDealsCount",
        "NumberOfAffiliatedFunds",
    ],
}

_year_of = lambda column: parse_date(pl.col(column)).dt.year()  # noqa: E731


#: How the year of a role is chosen (see :func:`role_events`).
YEAR_RULES = ("lenient", "strict")


def _read_people_table(cfg: PanelConfig, ids: pl.DataFrame, table: str, columns: list[str]) -> pl.DataFrame:
    """Read a person detail table, restricted to the people in ``ids``."""
    return nullify(read_raw(cfg, table, columns), MISSING_TOKENS).join(ids, on="PersonID", how="semi")


def fund_affiliations(cfg: PanelConfig, people: pl.DataFrame, *, positions: pl.DataFrame | None = None) -> pl.DataFrame:
    """The year each person became affiliated with each fund.

    A fund has no declared date: the affiliation cannot precede either the fund's
    vintage or the person's arrival at the firm that manages it, so the later of
    the two is used. The arrival is the person's oldest dated position at that
    firm. With only one of the two known, that one is used; with neither, the
    year is null.

    :param cfg: Pipeline paths.
    :param people: Frame carrying the ``PersonID`` to cover.
    :param positions: ``PersonPositionRelation`` (``PersonID``, ``EntityID``,
        ``StartDate``) already read for these people; read here if omitted.
    :return: One row per row of ``PersonAffiliatedFundRelation``, with
        ``Vintage``, ``Arrival`` and ``AffiliationYear``.
    """
    ids = people.select("PersonID").unique()
    if positions is None:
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


def role_events(cfg: PanelConfig, people: pl.DataFrame, *, year_rule: str = "lenient") -> pl.DataFrame:
    """Every role of a person, one row each, with the year it started.

    Roles come from five detail tables (positions, board seats, advisory roles,
    deals, fund affiliations). The end date plays no part. The year is chosen by
    ``year_rule``:

    ``lenient``, the full cascade:

    1. the declared date;
    2. the founding year of the entity the role is held in: not the real date,
       but a role cannot start before the entity exists;
    3. the person's first known year, the earliest of those resolved above on
       their other roles. The entities that reach this point are companies outside
       the extraction, or entity-persons such as angels, and have no founding year
       to anchor to;
    4. year zero, meaning "counts in every year", for a person with no other dated
       role at all.

    ``strict``: the declared date only. A role without one keeps a null year and
    ``origin = "undated"``, so it is still counted (and can be reported) but
    belongs to no year. The founding-year exception is not applied, because
    telling an entity that ceased before T apart needs outcome fields.

    A fund affiliation is dated by :func:`fund_affiliations` and counts as
    declared under both rules.

    :param cfg: Pipeline paths.
    :param people: Frame carrying the ``PersonID`` to cover.
    :param year_rule: ``"lenient"`` or ``"strict"``.
    :return: One row per role read: ``PersonID``, ``year``, ``group``, ``source``, ``origin``.
    :raises ValueError: If a row read does not produce exactly one event.
    """
    if year_rule not in YEAR_RULES:
        raise ValueError(f"year_rule must be one of {YEAR_RULES}, got {year_rule!r}")
    ids = people.select("PersonID").unique()

    def read(table: str, columns: list[str]) -> pl.DataFrame:
        return _read_people_table(cfg, ids, table, columns)

    # Founding years of every entity a role can be held in, companies and
    # investment firms alike. An identifier present in both tables is the same
    # entity, and the company table wins.
    founding = (
        pl.concat(
            [
                nullify(read_raw(cfg, "Company", ["CompanyID", "YearFounded"]), MISSING_TOKENS).select(
                    pl.col("CompanyID").alias("Entity"),
                    pl.col("YearFounded").cast(pl.Int64, strict=False).alias("Founding"),
                ),
                nullify(read_raw(cfg, "Investor", ["InvestorID", "YearFounded"]), MISSING_TOKENS).select(
                    pl.col("InvestorID").alias("Entity"),
                    pl.col("YearFounded").cast(pl.Int64, strict=False).alias("Founding"),
                ),
            ]
        )
        .drop_nulls()
        .unique("Entity", keep="first", maintain_order=True)
    )

    positions = read("PersonPositionRelation", ["PersonID", "EntityID", "StartDate"])
    seats = read("PersonBoardSeatRelation", ["PersonID", "CompanyID", "StartDate"])
    advisory = read("PersonAdvisoryRelation", ["PersonID", "EntityID", "StartDate"])
    deals = read("PersonAffiliatedDealRelation", ["PersonID", "CompanyID", "DealDate"])
    dated_funds = fund_affiliations(cfg, people, positions=positions)

    sources = {
        "positions": (positions, "EntityID", _year_of("StartDate"), "Positions"),
        "seats": (seats, "CompanyID", _year_of("StartDate"), "Seats"),
        "advisory": (advisory, "EntityID", _year_of("StartDate"), "OtherRoles"),
        "deals": (deals, "CompanyID", _year_of("DealDate"), "OtherRoles"),
        "funds": (dated_funds, "InvestorID", pl.col("AffiliationYear"), "OtherRoles"),
    }

    def events(name: str, rows: pl.DataFrame, entity: str, year: pl.Expr, group: str):
        """One event per role: declared date, else (lenient) the entity's founding year."""
        if year_rule == "strict":
            return rows.select(
                "PersonID",
                year.cast(pl.Int64).alias("year"),
                pl.lit(group).alias("group"),
                pl.lit(name).alias("source"),
                pl.when(year.is_not_null()).then(pl.lit("declared")).otherwise(pl.lit("undated")).alias("origin"),
            )
        return rows.join(founding, left_on=entity, right_on="Entity", how="left").select(
            "PersonID",
            pl.coalesce(year, pl.col("Founding"), pl.lit(0)).cast(pl.Int64).alias("year"),
            pl.lit(group).alias("group"),
            pl.lit(name).alias("source"),
            pl.when(year.is_not_null())
            .then(pl.lit("declared"))
            .when(pl.col("Founding").is_not_null())
            .then(pl.lit("founding"))
            .otherwise(pl.lit("always"))
            .alias("origin"),
        )

    all_events = pl.concat([events(name, *args) for name, args in sources.items()])

    if year_rule == "lenient":
        # Step three of the cascade needs every event of the person, so it cannot run
        # inside the function above.
        first_year = (
            all_events.filter(pl.col("origin") != "always")
            .group_by("PersonID")
            .agg(pl.col("year").min().alias("_first"))
        )
        all_events = (
            all_events.join(first_year, on="PersonID", how="left")
            .with_columns(
                pl.when(pl.col("origin") != "always")
                .then(pl.col("origin"))
                .when(pl.col("_first").is_not_null())
                .then(pl.lit("first known year"))
                .otherwise(pl.lit("always"))
                .alias("origin"),
                pl.when(pl.col("origin") == "always")
                .then(pl.col("_first").fill_null(0))
                .otherwise(pl.col("year"))
                .cast(pl.Int64)
                .alias("year"),
            )
            .drop("_first")
        )

    # Every row read has to produce exactly one event: a join that duplicated or
    # lost rows would show up here. Under strict the undated rows are still
    # events (origin "undated"), so they are counted apart, not lost.
    for name, (rows, *_) in sources.items():
        produced = all_events.filter(pl.col("source") == name)
        if produced.height != rows.height:
            raise ValueError(f"{name}: {rows.height} rows read but {produced.height} events")
    return all_events


def experience_events(cfg: PanelConfig, people: pl.DataFrame, *, year_rule: str = "lenient") -> pl.DataFrame:
    """How many roles each person had started, year by year.

    The experience at year Y is the number of roles started by Y, finished or
    not, with the years of :func:`role_events`. Under ``strict`` the undated roles
    belong to no year and are left out; ``role_events(...).filter(origin ==
    "undated")`` counts them.

    :param cfg: Pipeline paths.
    :param people: Frame carrying the ``PersonID`` to cover.
    :param year_rule: ``"lenient"`` or ``"strict"``.
    :return: One row per (person, year) in which something changed, with the
        cumulative number of roles of each group.
    """
    return (
        role_events(cfg, people, year_rule=year_rule)
        .filter(pl.col("origin") != "undated")
        .group_by("PersonID", "year")
        .agg(*[(pl.col("group") == g).sum().cast(pl.Int64).alias(g) for g in ROLE_GROUPS])
        .sort("PersonID", "year")
        .with_columns(*[pl.col(g).cum_sum().over("PersonID") for g in ROLE_GROUPS])
    )


def check_experience_counts(
    cfg: PanelConfig, experience: pl.DataFrame, *, undated: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Compare the rebuilt counts with the counters the source declares.

    Two comparisons. Counter by counter, each one of ``Person.csv`` against the
    rows of its own detail table. And group by group, the sum of those counters
    against the last row of the rebuilt table, which by construction holds every
    role of any year: a difference there would be a defect of
    :func:`experience_events`, and raises.

    Under ``strict`` the roles without a declared date belong to no year, so the
    last row misses them: pass them as ``undated`` and they are added back to the
    group check, so that the check stays exact and the discarded rows are counted
    apart rather than hidden.

    A counter left empty counts as zero, as it does upstream. Whatever difference
    survives is an inconsistency of the source, and the detail table is the more
    complete of the two.

    :param cfg: Pipeline paths.
    :param experience: Output of :func:`experience_events`.
    :param undated: Under ``strict``, ``role_events(...)`` filtered to
        ``origin == "undated"``.
    :return: Per group, how many rows were discarded as undated; then one row per counter: how many people match, and how the rest split
        between an empty and a filled counter.
    :raises ValueError: If a group does not reproduce its detail tables.
    """
    last = experience.sort("PersonID", "year").group_by("PersonID").agg(pl.col(*COUNTERS_BY_GROUP).last())
    if undated is not None:
        # Undated roles of people with no dated role at all have no last row;
        # they enter with zero dated roles.
        dropped = undated.group_by("PersonID").agg(
            *[(pl.col("group") == g).sum().cast(pl.Int64).alias(f"undated_{g}") for g in COUNTERS_BY_GROUP]
        )
        last = last.join(dropped, on="PersonID", how="full", coalesce=True).with_columns(
            pl.col(g).fill_null(0) + pl.col(f"undated_{g}").fill_null(0) for g in COUNTERS_BY_GROUP
        )
    people = last.select("PersonID")

    tables: dict[str, pl.DataFrame] = {}
    for table, status in ROLE_COUNTERS.values():
        if table not in tables:
            columns = ["PersonID", "IsCurrent"] if status is not None else ["PersonID"]
            tables[table] = nullify(read_raw(cfg, table, columns), MISSING_TOKENS).join(
                people, on="PersonID", how="semi"
            )
    rows = people
    for counter, (table, status) in ROLE_COUNTERS.items():
        rows_of = tables[table]
        if status is not None:
            rows_of = rows_of.filter(pl.col("IsCurrent") == status)
        rows = rows.join(
            rows_of.group_by("PersonID").agg(pl.len().cast(pl.Int64).alias(f"rows_{counter}")),
            on="PersonID",
            how="left",
        )
    rows = rows.with_columns(pl.col("^rows_.*$").fill_null(0))

    declared = nullify(read_raw(cfg, "Person", ["PersonID", "FullName", *ROLE_COUNTERS]), MISSING_TOKENS).with_columns(
        to_num(c) for c in ROLE_COUNTERS
    )
    comparison = people.join(declared, on="PersonID", how="left").join(rows, on="PersonID").join(last, on="PersonID")

    for group, counters in COUNTERS_BY_GROUP.items():
        wrong = comparison.filter(pl.sum_horizontal([f"rows_{c}" for c in counters]) != pl.col(group)).height
        if wrong:
            raise ValueError(f"{group}: {wrong} people whose last row differs from their tables")

    report = []
    if undated is not None:
        report.append(
            pl.DataFrame(
                {
                    "counter": [f"undated {g}" for g in COUNTERS_BY_GROUP],
                    "undated": [last[f"undated_{g}"].fill_null(0).sum() for g in COUNTERS_BY_GROUP],
                }
            )
        )
    for counter in ROLE_COUNTERS:
        empty, n = pl.col(counter).is_null(), pl.col(f"rows_{counter}")
        differs = pl.col(counter).fill_null(0) != n
        report.append(
            comparison.select(
                pl.lit(counter).alias("counter"),
                (~differs).sum().alias("equal"),
                (empty & differs).sum().alias("differ, counter empty"),
                (~empty & differs).sum().alias("differ, counter filled"),
            )
        )
    return pl.concat(report, how="diagonal")
