"""The common schema: the contract between dataset adapters and the rest of the pipeline.

Every adapter returns a dict ``{table name: polars DataFrame}`` with at least the
columns and types below; extra columns are allowed. Nothing downstream of the adapter
reads a raw table.
"""

from __future__ import annotations

import polars as pl

S, D, I, F, B = pl.String, pl.Date, pl.Int64, pl.Float64, pl.Boolean

SCHEMA: dict[str, dict[str, pl.DataType]] = {
    # One completed, dated VC round. amount is null when undeclared, never zero.
    # date_quality: declared | jan1 (declared on 1 January, often year only) | repaired.
    "rounds": {"round_id": S, "company_id": S, "date": D, "quarter": S, "stage": S, "amount": F, "date_quality": S},
    # A VC round that never closed (failed, postponed, still open at the extraction), dated by when it was open:
    # only a candidate, never a choice. Not in rounds, so the histories, the market and the portfolios, which read
    # rounds, cannot hold it. amount = the amount sought, never null.
    "uncompleted_rounds": {
        "round_id": S,
        "company_id": S,
        "date": D,
        "quarter": S,
        "stage": S,
        "amount": F,
        "date_quality": S,
    },
    # The people linked to an uncompleted round (in talks for it): not a candidate for them.
    "uncompleted_people": {"person_id": S, "round_id": S},
    "companies": {
        "company_id": S,
        "sector": S,
        "industry_group": S,
        "industry_code": S,
        "verticals": pl.List(S),
        "country": S,
        "year_founded": I,
    },
    # How many of the person's rounds are angel rounds and how many are for an org
    # (whole extraction: a count up to t is computed in person_features).
    "people": {"person_id": S, "n_angel_rounds": I, "n_other_rounds": I},
    # An institutional investor (the paper's "fund"). Time-varying size is not here:
    # it is rebuilt as of t in person_features, a snapshot would leak.
    "orgs": {"org_id": S, "org_type": S, "org_category": S, "year_founded": I},
    # One person in one round. entity_id = who the person represents (null when an angel
    # invests through a group of angels that counts as a co-investor); org_id = the
    # same when it is an institutional investor, null for an angel round.
    "person_rounds": {
        "person_id": S,
        "round_id": S,
        "date": D,
        "entity_id": S,
        "org_id": S,
        "is_angel": B,
        "is_lead": B,
    },
    "org_rounds": {"org_id": S, "round_id": S, "date": D, "fund_ids": pl.List(S), "is_lead": B},
    # A person in an org for a period. date_quality: declared | fund | undated
    # (start_year null). end_year is a declared fact: use it only when < t.
    # role: the declared level of a position (null for a fund affiliation).
    "affiliations": {"person_id": S, "org_id": S, "start_year": I, "end_year": I, "date_quality": S, "role": S},
    # An org's size as of the end of a year: investments made and median round
    # amount up to and including that year (rebuilt from dated rounds, never a
    # snapshot). Only years in which the org invested; use the latest year < t.year.
    "org_years": {"org_id": S, "year": I, "n_investments": I, "median_round_amount": F},
    # The startup of a round (uncompleted ones included) as of the year before the round (every value dated by then):
    # path = first | other | non_vc (earlier deals); team_* null = team unknown.
    "startups": {"round_id": S, "path": S, "team_size": I},
}

KEYS: dict[str, list[str]] = {
    "rounds": ["round_id"],
    "uncompleted_rounds": ["round_id"],
    "uncompleted_people": ["person_id", "round_id"],
    "companies": ["company_id"],
    "people": ["person_id"],
    "orgs": ["org_id"],
    "person_rounds": ["person_id", "round_id"],
    "org_rounds": ["org_id", "round_id"],
    "org_years": ["org_id", "year"],
    "startups": ["round_id"],
}

STAGES = ("Angel", "Seed", "Early", "Later")
PATHS = ("first", "other", "non_vc")

# (child table, column, parent table, parent key)
REFERENCES = [
    ("rounds", "company_id", "companies", "company_id"),
    ("uncompleted_rounds", "company_id", "companies", "company_id"),
    ("uncompleted_people", "person_id", "people", "person_id"),
    ("uncompleted_people", "round_id", "uncompleted_rounds", "round_id"),
    ("person_rounds", "person_id", "people", "person_id"),
    ("person_rounds", "round_id", "rounds", "round_id"),
    ("person_rounds", "org_id", "orgs", "org_id"),
    ("org_rounds", "org_id", "orgs", "org_id"),
    ("org_rounds", "round_id", "rounds", "round_id"),
    ("affiliations", "person_id", "people", "person_id"),
    ("affiliations", "org_id", "orgs", "org_id"),
    ("org_years", "org_id", "orgs", "org_id"),
    ("startups", "round_id", "all_rounds", "round_id"),  # all_rounds: rounds and uncompleted_rounds
]


def quarter_of(date: pl.Expr) -> pl.Expr:
    """``2022Q1``-style label; every adapter uses this so quarters compare across datasets."""
    return pl.format("{}Q{}", date.dt.year(), date.dt.quarter())


def all_rounds(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """``rounds`` and ``uncompleted_rounds`` together: every round that can be a candidate. Only to look a candidate
    up; what describes the past (histories, market, portfolios, reference cuts) reads ``rounds``."""
    columns = list(SCHEMA["rounds"])
    return pl.concat([tables["rounds"].select(columns), tables["uncompleted_rounds"].select(columns)])


def validate(tables: dict[str, pl.DataFrame]) -> None:
    """Check that ``tables`` honours the common schema; raise listing every violation.

    :raises ValueError: On a missing table or column, a wrong type, a duplicated or
        null key, a dangling reference, or a rule of the schema broken.
    """
    errors: list[str] = []
    for name, columns in SCHEMA.items():
        if name not in tables:
            errors.append(f"{name}: missing table")
            continue
        df = tables[name]
        for col, dtype in columns.items():
            if col not in df.columns:
                errors.append(f"{name}.{col}: missing column")
            elif df.schema[col] != dtype:
                errors.append(f"{name}.{col}: {df.schema[col]} instead of {dtype}")
    if errors:
        raise ValueError("schema violations:\n  " + "\n  ".join(errors))

    for name, key in KEYS.items():
        df = tables[name]
        if df.select(pl.any_horizontal(pl.col(key).is_null()).any()).item():
            errors.append(f"{name}: null in key {key}")
        if df.select(key).is_duplicated().any():
            errors.append(f"{name}: duplicated key {key}")

    parents = {**tables, "all_rounds": all_rounds(tables)}
    for child, col, parent, key in REFERENCES:
        dangling = (
            tables[child].filter(pl.col(col).is_not_null() & ~pl.col(col).is_in(parents[parent][key].implode())).height
        )
        if dangling:
            errors.append(f"{child}.{col}: {dangling} rows not in {parent}.{key}")

    r, u, both = tables["rounds"], tables["uncompleted_rounds"], parents["all_rounds"]
    rules = {
        "uncompleted_rounds: round also in rounds": u.join(r, on="round_id", how="semi").height,
        "uncompleted_rounds: null amount": u["amount"].is_null().sum(),
        "uncompleted_rounds: date not declared": (u["date_quality"] != "declared").sum(),
        "uncompleted_rounds: company with a completed round in the quarter": u.join(
            r.filter(pl.col("date_quality") == "declared"), on=["company_id", "quarter"], how="semi"
        ).height,
        "rounds: null date": both["date"].is_null().sum(),
        "rounds: amount <= 0 (unknown must be null)": (both["amount"] <= 0).sum(),
        "rounds: stage outside STAGES": (~both["stage"].is_in(STAGES)).sum(),
        "rounds: quarter inconsistent with date": both.filter(pl.col("quarter") != quarter_of(pl.col("date"))).height,
        "person_rounds: date differs from the round's": tables["person_rounds"]
        .join(r.select("round_id", pl.col("date").alias("_d")), on="round_id")
        .filter(pl.col("date") != pl.col("_d"))
        .height,
        "people: n_angel_rounds / n_other_rounds differ from person_rounds": tables["people"]
        .join(
            tables["person_rounds"]
            .group_by("person_id")
            .agg(pl.col("is_angel").sum().cast(I).alias("_a"), (~pl.col("is_angel")).sum().cast(I).alias("_o")),
            on="person_id",
            how="left",
        )
        .filter(
            (pl.col("n_angel_rounds") != pl.col("_a").fill_null(0))
            | (pl.col("n_other_rounds") != pl.col("_o").fill_null(0))
        )
        .height,
        "person_rounds: angel round with an org_id": tables["person_rounds"]
        .filter(pl.col("is_angel") & pl.col("org_id").is_not_null())
        .height,
        "startups: path outside PATHS": (~tables["startups"]["path"].is_in(PATHS)).sum(),
        "startups: team_size <= 0 (unknown must be null)": (tables["startups"]["team_size"] <= 0).sum(),
        "affiliations: start_year null but not undated": tables["affiliations"]
        .filter(pl.col("start_year").is_null() != (pl.col("date_quality") == "undated"))
        .height,
    }
    errors += [f"{msg} ({n} rows)" for msg, n in rules.items() if n]
    if errors:
        raise ValueError("schema violations:\n  " + "\n  ".join(errors))
