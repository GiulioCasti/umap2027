"""Step 2: the choices to predict (events) and their split.

An event is a **new** investment of a person in a company: neither the person nor
the entity they represent had invested in that company before the round's date.
Every event carries ``cut``, the date before which everything a model sees must
fall (``date < cut``). It is the single place where ``history_cut`` acts:

- ``history_cut: quarter`` -> ``cut`` = the first day of the choice's quarter, for
  every split: the candidates are the rounds of that quarter, so none of them is
  in a history, and ``cut`` does not reveal the day of the choice;
- ``history_cut: T`` -> ``cut`` = 1 January of the window's T for test events,
  of the event's own year for train and validation events.

There is no cut at the date of the choice: ``cut`` would equal the chosen round's
date (the rounds of that day are ~40 of ~3,000 candidates), and the rounds of the
quarter before it would be in the histories while the chosen one never is.

Follow-on is decided on the event's own date, whatever the cut: it defines which
choices are new, it is not information handed to a model.

:func:`movers` marks the events where the person invests for an org they never invested
with (for the mover test of the analysis; not a column of ``events``).
"""

from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl

from p1pipe.histories import represented_org

S, D, I, B = pl.String, pl.Date, pl.Int64, pl.Boolean

EVENTS_SCHEMA: dict[str, pl.DataType] = {
    "event_id": S, "window": S, "split": S, "person_id": S, "round_id": S, "company_id": S,
    "t": D, "cut": D, "quarter": S, "entity_id": S, "org_id": S, "is_angel": B, "n_history": I,
}
SPLITS = ("train", "val", "test")


def _to_date(value: Any) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def new_investments(tables: dict[str, pl.DataFrame], org_follow_on: str) -> pl.DataFrame:
    """Person-round rows that are not follow-ons, with company, quarter and date quality.

    Follow-on: the person, or the entity they represent, invested in the same
    company on an earlier date. Rounds on the same date are not follow-ons of each
    other. ``org_follow_on`` picks where the entity's investments are read from:
    ``org_rounds`` (all its participations) or ``person_rounds`` (only those made
    through people in the data).
    """
    if org_follow_on not in ("org_rounds", "person_rounds"):
        raise ValueError("events.org_follow_on must be org_rounds or person_rounds")
    company = tables["rounds"].select("round_id", "company_id", "quarter", "date_quality")
    pr = tables["person_rounds"].join(company, on="round_id")
    first_person = pr.group_by("person_id", "company_id").agg(pl.col("date").min().alias("_first_person"))
    if org_follow_on == "org_rounds":
        entity_rounds = tables["org_rounds"].join(company, on="round_id").select(
            pl.col("org_id").alias("entity_id"), "company_id", "date"
        )
    else:
        entity_rounds = pr.select("entity_id", "company_id", "date")
    first_entity = entity_rounds.group_by("entity_id", "company_id").agg(pl.col("date").min().alias("_first_entity"))
    return (
        pr.join(first_person, on=["person_id", "company_id"])
        .join(first_entity, on=["entity_id", "company_id"], how="left")
        .filter(
            (pl.col("date") <= pl.col("_first_person"))
            & ((pl.col("date") <= pl.col("_first_entity")) | pl.col("_first_entity").is_null())
        )
        .drop("_first_person", "_first_entity")
    )


def assign_windows(new: pl.DataFrame, pipeline: dict[str, Any]) -> pl.DataFrame:
    """One row per (window, split, event): test = inside the window, train/val = the
    ``past_years`` years before T; val = the ``validation_months`` of year T-1, train the rest.

    A row can belong to two windows (2023 is W1 test and W2 train): ``event_id``
    starts with the window, so the two are different events.
    """
    cut_mode = pipeline["history_cut"]
    if cut_mode not in ("quarter", "T"):
        raise ValueError("history_cut must be 'quarter' or 'T'")
    val_months = list(pipeline["events"]["validation_months"])
    years = int(pipeline["events"]["past_years"])
    if years < 1:
        raise ValueError("events.past_years must be at least 1")
    parts = []
    for name, w in pipeline["windows"].items():
        T, start, end = int(w["T"]), _to_date(w["start"]), _to_date(w["end"])
        test = new.filter(pl.col("date").is_between(start, end)).with_columns(
            pl.lit("test").alias("split"), pl.lit(date(T, 1, 1)).alias("_cut_T")
        )
        year = pl.col("date").dt.year()
        before = new.filter(year.is_between(T - years, T - 1)).with_columns(
            pl.when((year == T - 1) & pl.col("date").dt.month().is_in(val_months))
            .then(pl.lit("val")).otherwise(pl.lit("train")).alias("split"),
            pl.date(year, 1, 1).alias("_cut_T"),
        )
        parts.append(pl.concat([test, before]).with_columns(pl.lit(name).alias("window")))
    out = pl.concat(parts)
    cut = pl.col("date").dt.truncate("1q") if cut_mode == "quarter" else pl.col("_cut_T")
    return out.with_columns(cut.alias("cut")).drop("_cut_T")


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
    """The rows of :func:`assign_windows` with ``n_history`` that are events, as
    :data:`EVENTS_SCHEMA`, checked by :func:`check_events`.

    At least ``min_history`` rounds of the person before the cut; with
    ``exclude_jan1_rounds`` the rounds whose date is 1 January or repaired are not
    events (they stay in the histories).
    """
    opts = pipeline["events"]
    ev = rows.filter(pl.col("n_history") >= opts["min_history"])
    if opts["exclude_jan1_rounds"]:
        ev = ev.filter(pl.col("date_quality") == "declared")
    ev = ev.select(
        pl.format("{}|{}|{}", "window", "person_id", "round_id").alias("event_id"),
        "window", "split", "person_id", "round_id", "company_id",
        pl.col("date").alias("t"), "cut", "quarter", "entity_id", "org_id", "is_angel", "n_history",
    ).sort("window", "split", "t", "event_id")
    check_events(ev, pipeline["history_cut"])
    return ev


def build_events(tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """The events of every window and split: :func:`new_investments`,
    :func:`assign_windows`, :func:`count_history`, :func:`select_events`."""
    rows = assign_windows(new_investments(tables, pipeline["events"]["org_follow_on"]), pipeline)
    years = pipeline["histories"]["history_years"]  # n_history counts the rounds of the person's history window
    rows = rows.with_columns(count_history(rows, tables["person_rounds"], years).alias("n_history"))
    return select_events(rows, pipeline)


def check_events(events: pl.DataFrame, history_cut: str) -> None:
    """Types, unique ids, known splits, and the cut never after the choice.

    :raises ValueError: On any violation.
    """
    errors = [f"{c}: missing or {events.schema.get(c)} instead of {t}" for c, t in EVENTS_SCHEMA.items() if events.schema.get(c) != t]
    if errors:
        raise ValueError("events: " + "; ".join(errors))
    checks = {
        "duplicated event_id": events["event_id"].is_duplicated().sum(),
        "unknown split": (~events["split"].is_in(SPLITS)).sum(),
        "cut after t": (events["cut"] > events["t"]).sum(),
        "cut not the start of the quarter with history_cut quarter":
            (events["cut"] != events["t"].dt.truncate("1q")).sum() if history_cut == "quarter" else 0,
        "angel event with an org_id": events.filter(pl.col("is_angel") & pl.col("org_id").is_not_null()).height,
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


def with_investor_type(events: pl.DataFrame, orgs: pl.DataFrame) -> pl.DataFrame:
    """Add ``investor_type``: "Angel (individual)" for an angel event, else the org's category
    (where "Angel" means an angel group or network, an org)."""
    return events.join(orgs.select("org_id", "org_category"), on="org_id", how="left").with_columns(
        pl.when(pl.col("is_angel")).then(pl.lit("Angel (individual)")).otherwise(pl.col("org_category")).alias("investor_type")
    ).drop("org_category")


def movers(events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """Which events are a person's first choice for an org they never invested with: for
    analysis only (not a column of ``events``, which the models see).

    A mover is not an angel, has an org at the cut (:func:`p1pipe.histories.represented_org`), no round with
    it before the cut, and a round with another org inside the person's history window
    (``histories.history_years`` years before the cut; null = all the past).

    :return: ``event_id``, ``is_mover``, ``prev_org_id`` (the org of the latest such round,
        ties to the smallest id), ``prev_shared`` (share of ``prev_org_id``'s rounds in the
        same window that the new org also joined: high for twin funds of one manager; null
        when ``prev_org_id`` has no round there), in the order of ``events``.
    """
    years = pipeline["histories"]["history_years"]
    keyed = events.select("event_id", "person_id", "cut", "is_angel").with_columns(
        represented_org(events, tables, pipeline).alias("_org")
    ).with_columns(  # an angel is never a mover, even when angel_org: entity gives it an org
        pl.when(~pl.col("is_angel")).then(pl.col("_org")).alias("_org")
    ).drop("is_angel").with_row_index("_row")
    start = pl.col("cut").dt.offset_by(f"-{int(years)}y") if years is not None else pl.lit(None, dtype=pl.Date)
    in_window = (pl.col("date") < pl.col("cut")) & (start.is_null() | (pl.col("date") >= start))
    past = keyed.drop_nulls("_org").join(
        tables["person_rounds"].select("person_id", "date", "org_id").drop_nulls("org_id"), on="person_id"
    ).filter(pl.col("date") < pl.col("cut"))
    stayed = past.filter(pl.col("org_id") == pl.col("_org"))["_row"].unique()
    prev = (
        past.filter(in_window, pl.col("org_id") != pl.col("_org"), ~pl.col("_row").is_in(stayed.implode()))
        .sort("_row", "date", "org_id", descending=[False, True, False])
        .unique("_row", keep="first")
        .select("_row", "cut", "_org", pl.col("org_id").alias("prev_org_id"))
    )
    org_rounds = tables["org_rounds"].select("org_id", "round_id", "date")
    shared = (
        prev.join(org_rounds, left_on="prev_org_id", right_on="org_id")
        .filter(in_window)
        .join(org_rounds.select(pl.col("org_id").alias("_org"), "round_id", pl.lit(True).alias("_both")),
              on=["_org", "round_id"], how="left")
        .group_by("_row")
        .agg(pl.col("_both").fill_null(False).mean().alias("prev_shared"))
    )
    return (
        keyed.join(prev.select("_row", "prev_org_id"), on="_row", how="left")
        .join(shared, on="_row", how="left")
        .sort("_row")
        .select("event_id", pl.col("prev_org_id").is_not_null().alias("is_mover"), "prev_org_id", "prev_shared")
    )
