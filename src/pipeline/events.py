"""Step 2: the choices to predict (events) and their split.

A **choice** is a new investment of a person in a company: neither the person nor
the entity they represent had invested in that company before the round's date.
An **event** is a person in a quarter with at least one choice: every choice of the
quarter is a positive of the same list, against the same negatives. Every event
carries ``cut``, the date before which everything a model sees must fall (``date <
cut``): the first day of the quarter, for every split. The candidates are the rounds
of that quarter, so none of them is in a history, and ``cut`` does not reveal the
day of a choice.

The choices are the answer: they stay in the column ``choices`` (round, company,
date, the entity the person represented, its org, whether as an angel), which a
model never sees (:meth:`pipeline.models.base.ChoiceData.for_scoring`); in which
capacity the person chose (angel or fund) is a group of the analysis only.
:func:`chosen` gives one row per choice.

There is no cut at the date of the choice: ``cut`` would equal the chosen round's
date (the rounds of that day are ~40 of ~3,000 candidates), and the rounds of the
quarter before it would be in the histories while the chosen one never is.

Follow-on is decided on the event's own date, whatever the cut: it defines which
choices are new, it is not information handed to a model. A choice must also be new for the
person's org at the cut (:func:`drop_org_portfolio`): the org is read at the cut, never from the
chosen round, and the candidates leave out the same companies.

:func:`movers` marks the choices made for an org the person never invested with (the mover
test of the analysis; not a column of ``events``).
"""

from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl

from pipeline.histories import represented_org

S, D, I, B = pl.String, pl.Date, pl.Int64, pl.Boolean

#: One choice (a positive): the chosen round, its company and date, the entity the person represented, its org
#: (null for an angel round), whether as an angel.
CHOICE_SCHEMA: dict[str, pl.DataType] = {
    "round_id": S,
    "company_id": S,
    "t": D,
    "entity_id": S,
    "org_id": S,
    "is_angel": B,
}
EVENTS_SCHEMA: dict[str, pl.DataType] = {
    "event_id": S,
    "window": S,
    "split": S,
    "person_id": S,
    "cut": D,
    "quarter": S,
    "n_history": I,
    "choices": pl.List(pl.Struct(CHOICE_SCHEMA)),
}
SPLITS = ("train", "val", "test")


def _to_date(value: Any) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def new_investments(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Person-round rows that are not follow-ons, with company, quarter and date quality.

    Follow-on: the person, or the entity they represent, invested in the same
    company on an earlier date. Rounds on the same date are not follow-ons of each
    other. The entity's investments are all its participations (``org_rounds``),
    not only those made through people in the data.
    """
    company = tables["rounds"].select("round_id", "company_id", "quarter", "date_quality")
    pr = tables["person_rounds"].join(company, on="round_id")
    first_person = pr.group_by("person_id", "company_id").agg(pl.col("date").min().alias("_first_person"))
    first_entity = first_org_rounds(tables).rename({"org_id": "entity_id", "first": "_first_entity"})
    return (
        pr.join(first_person, on=["person_id", "company_id"])
        .join(first_entity, on=["entity_id", "company_id"], how="left")
        .filter(
            (pl.col("date") <= pl.col("_first_person"))
            & ((pl.col("date") <= pl.col("_first_entity")) | pl.col("_first_entity").is_null())
        )
        .drop("_first_person", "_first_entity")
    )


def first_org_rounds(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """``org_id``, ``company_id``, ``first``: the date of each org's first round in each company, from all its
    participations (``org_rounds``)."""
    company = tables["rounds"].select("round_id", "company_id")
    return (
        tables["org_rounds"]
        .join(company, on="round_id")
        .group_by("org_id", "company_id")
        .agg(pl.col("date").min().alias("first"))
    )


def drop_org_portfolio(rows: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """Drop the rows (``person_id``, ``company_id``, ``cut``) whose company the person's org at the cut
    (:func:`pipeline.histories.represented_org`) had invested in before the cut: new for the person, not for
    their fund (an angel investing where their fund already is). The org is read at the cut, never from the
    chosen round, which is the answer; the candidates leave out the same companies."""
    org = rows.select("company_id").with_columns(represented_org(rows, tables, pipeline).alias("org_id"))
    first = org.join(first_org_rounds(tables), on=["org_id", "company_id"], how="left", maintain_order="left")["first"]
    return rows.filter(~(first < rows["cut"]).fill_null(False))


def assign_windows(new: pl.DataFrame, pipeline: dict[str, Any]) -> pl.DataFrame:
    """One row per (window, split, event): test = inside the window, train/val = the
    ``past_years`` years before T; val = the ``validation_months`` of year T-1, train the rest.

    A row can belong to two windows (2023 is W1 test and W2 train): ``event_id``
    starts with the window, so the two are different events.
    """
    val_months = list(pipeline["events"]["validation_months"])
    years = int(pipeline["events"]["past_years"])
    if years < 1:
        raise ValueError("events.past_years must be at least 1")
    parts = []
    for name, w in pipeline["windows"].items():
        T, start, end = int(w["T"]), _to_date(w["start"]), _to_date(w["end"])
        test = new.filter(pl.col("date").is_between(start, end)).with_columns(pl.lit("test").alias("split"))
        year = pl.col("date").dt.year()
        before = new.filter(year.is_between(T - years, T - 1)).with_columns(
            pl.when((year == T - 1) & pl.col("date").dt.month().is_in(val_months))
            .then(pl.lit("val"))
            .otherwise(pl.lit("train"))
            .alias("split"),
        )
        parts.append(pl.concat([test, before]).with_columns(pl.lit(name).alias("window")))
    return pl.concat(parts).with_columns(pl.col("date").dt.truncate("1q").alias("cut"))


def count_history(rows: pl.DataFrame, person_rounds: pl.DataFrame, years: int | None = None) -> pl.Series:
    """For each row (``person_id``, ``cut``), how many rounds the person made with date < cut
    and, with ``years``, not before ``cut - years`` (the window of the person's history)."""
    keyed = rows.select("person_id", "cut").with_row_index("_row")
    in_window = pl.col("_d") < pl.col("cut")
    if years is not None:
        in_window = in_window & (pl.col("_d") >= pl.col("cut").dt.offset_by(f"-{int(years)}y"))
    counts = (
        keyed.join(person_rounds.select("person_id", pl.col("date").alias("_d")), on="person_id", how="left")
        .group_by("_row")
        .agg(in_window.sum().cast(pl.Int64).alias("n_history"))
    )
    return keyed.join(counts, on="_row", how="left").sort("_row")["n_history"].fill_null(0)


def select_events(rows: pl.DataFrame, pipeline: dict[str, Any]) -> pl.DataFrame:
    """The rows of :func:`assign_windows` with ``n_history`` that are choices, gathered into events (person,
    quarter: ``event_id`` = window|person|quarter), as :data:`EVENTS_SCHEMA`, checked by :func:`check_events`.

    At least ``min_history`` rounds of the person before the cut; with
    ``exclude_jan1_rounds`` the rounds whose date is 1 January or repaired are not
    choices (they stay in the histories).
    """
    opts = pipeline["events"]
    ev = rows.filter(pl.col("n_history") >= opts["min_history"])
    if opts["exclude_jan1_rounds"]:
        ev = ev.filter(pl.col("date_quality") == "declared")
    choice = pl.struct("round_id", "company_id", pl.col("date").alias("t"), "entity_id", "org_id", "is_angel").sort_by(
        "date", "round_id"
    )
    ev = (
        ev.group_by("window", "split", "person_id", "quarter", "cut")
        .agg(pl.col("n_history").first(), choice.alias("choices"))
        .select(
            pl.format("{}|{}|{}", "window", "person_id", "quarter").alias("event_id"),
            "window",
            "split",
            "person_id",
            "cut",
            "quarter",
            "n_history",
            "choices",
        )
        .sort("window", "split", "cut", "event_id")
    )
    check_events(ev)
    return ev


def chosen(events: pl.DataFrame) -> pl.DataFrame:
    """One row per choice: ``event_id``, ``person_id``, ``cut``, ``quarter`` and :data:`CHOICE_SCHEMA`. Reads the
    answer: for the candidates, the checks and the analysis."""
    return events.select("event_id", "person_id", "cut", "quarter", "choices").explode("choices").unnest("choices")


def build_events(tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """The events of every window and split: :func:`new_investments`,
    :func:`assign_windows`, :func:`count_history`, :func:`drop_org_portfolio`, :func:`select_events`."""
    rows = assign_windows(new_investments(tables), pipeline)
    years = pipeline["histories"]["history_years"]  # n_history counts the rounds of the person's history window
    rows = rows.with_columns(count_history(rows, tables["person_rounds"], years).alias("n_history"))
    rows = drop_org_portfolio(rows, tables, pipeline)
    return select_events(rows, pipeline)


def check_events(events: pl.DataFrame) -> None:
    """Types, unique ids, known splits, at least one choice, and the cut at the start of every choice's quarter.

    :raises ValueError: On any violation.
    """
    errors = [
        f"{c}: missing or {events.schema.get(c)} instead of {t}"
        for c, t in EVENTS_SCHEMA.items()
        if events.schema.get(c) != t
    ]
    if errors:
        raise ValueError("events: " + "; ".join(errors))
    c = chosen(events)
    checks = {
        "duplicated event_id": events["event_id"].is_duplicated().sum(),
        "unknown split": (~events["split"].is_in(SPLITS)).sum(),
        "event without choices": (events["choices"].list.len() == 0).sum(),
        "cut after t": (c["cut"] > c["t"]).sum(),
        "cut not the start of the quarter": (c["cut"] != c["t"].dt.truncate("1q")).sum(),
        "angel choice with an org_id": c.filter(pl.col("is_angel") & pl.col("org_id").is_not_null()).height,
    }
    bad = {k: v for k, v in checks.items() if v}
    if bad:
        raise ValueError(f"events: {bad}")


HISTORY_BANDS = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 4, "3–4"), (5, 9, "5–9"), (10, None, "10+")]


def history_band(col: str = "n_history") -> pl.Expr:
    """The history bands of the results: 0, 1, 2, 3–4, 5–9, 10+ past rounds."""
    expr = pl.lit(None, dtype=pl.String)
    for lo, hi, label in reversed(HISTORY_BANDS):
        cond = pl.col(col) >= lo if hi is None else pl.col(col).is_between(lo, hi)
        expr = pl.when(cond).then(pl.lit(label)).otherwise(expr)
    return expr.cast(pl.Enum([b[2] for b in HISTORY_BANDS])).alias("history_band")


def with_investor_type(events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """Add ``investor_type`` at the cut: the category of the person's org at the cut
    (:func:`pipeline.histories.represented_org`), "Angel (individual)" when there is none (where "Angel" as a
    category means an angel group or network, an org). Never read from the chosen rounds."""
    org = represented_org(events, tables, pipeline)
    cats = tables["orgs"].select(pl.col("org_id").alias("_org"), "org_category")
    return (
        events.with_columns(org.alias("_org"))
        .join(cats, on="_org", how="left", maintain_order="left")
        .with_columns(
            pl.when(pl.col("_org").is_null())
            .then(pl.lit("Angel (individual)"))
            .otherwise(pl.col("org_category"))
            .alias("investor_type")
        )
        .drop("_org", "org_category")
    )


#: The kinds of a choice for the mover test (:func:`movers`).
MOVER_KINDS = ("mover", "twin", "stayer", "other")


def movers(events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """The kind of each choice for the mover test: for the analysis only (it reads the answer).

    - ``stayer``: made for the person's org at the cut (:func:`pipeline.histories.represented_org`);
    - ``mover``: made for another org, with which the person never invested before the cut, by a person with
      an org at the cut;
    - ``twin``: a mover whose new org joined at least ``events.twin_share`` of the rounds of the org at the cut
      in the ``histories.history_years`` years before the cut (two funds of one manager: not a real move);
    - ``other``: an angel choice, a choice for another org already used, or a person without an org at the cut.

    :return: ``event_id``, ``round_id``, ``kind``, ``prev_org_id`` (the org at the cut), ``prev_shared`` (the
        share above; null for an angel choice and when the org at the cut has no round in the window), one row
        per choice.
    """
    years = pipeline["histories"]["history_years"]
    c = chosen(events).join(
        events.select("event_id").with_columns(represented_org(events, tables, pipeline).alias("prev_org_id")),
        on="event_id",
        how="left",
    )
    used = (
        c.select("event_id", "round_id", "person_id", "cut", "org_id")
        .drop_nulls("org_id")
        .join(tables["person_rounds"].select("person_id", pl.col("org_id"), pl.col("date")), on=["person_id", "org_id"])
        .filter(pl.col("date") < pl.col("cut"))
        .select("event_id", "round_id")
        .unique()
        .with_columns(pl.lit(True).alias("_used"))
    )
    start = pl.col("cut").dt.offset_by(f"-{int(years)}y") if years is not None else pl.lit(None, dtype=pl.Date)
    in_window = (pl.col("date") < pl.col("cut")) & (start.is_null() | (pl.col("date") >= start))
    org_rounds = tables["org_rounds"].select("org_id", "round_id", "date")
    shared = (
        c.select("event_id", "round_id", "cut", "org_id", "prev_org_id")
        .drop_nulls(["prev_org_id", "org_id"])
        .join(org_rounds.rename({"org_id": "prev_org_id", "round_id": "_r"}), on="prev_org_id")
        .filter(in_window)
        .join(
            org_rounds.select(pl.col("org_id"), pl.col("round_id").alias("_r"), pl.lit(True).alias("_both")),
            on=["org_id", "_r"],
            how="left",
        )
        .group_by("event_id", "round_id")
        .agg(pl.col("_both").fill_null(False).mean().alias("prev_shared"))
    )
    new_org = pl.col("org_id").is_not_null() & pl.col("prev_org_id").is_not_null() & pl.col("_used").is_null()
    new_org = new_org & (pl.col("org_id") != pl.col("prev_org_id"))
    twin = new_org & (pl.col("prev_shared") >= pipeline["events"]["twin_share"]).fill_null(False)
    kind = (
        pl.when(pl.col("org_id").is_not_null() & (pl.col("org_id") == pl.col("prev_org_id")))
        .then(pl.lit("stayer"))
        .when(twin)
        .then(pl.lit("twin"))
        .when(new_org)
        .then(pl.lit("mover"))
        .otherwise(pl.lit("other"))
    )
    return (
        c.join(used, on=["event_id", "round_id"], how="left")
        .join(shared, on=["event_id", "round_id"], how="left")
        .select(
            "event_id", "round_id", kind.cast(pl.Enum(list(MOVER_KINDS))).alias("kind"), "prev_org_id", "prev_shared"
        )
        .sort("event_id", "round_id")
    )
