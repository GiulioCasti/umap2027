from datetime import date

import polars as pl
import pytest

from pipeline import events as E
from pipeline import schema
from pipeline.config import apply_override
from synthetic import make_tables

PIPELINE = {
    "windows": {
        "W1": {"T": 2022, "start": "2022-01-01", "end": "2023-12-31"},
        "W2": {"T": 2024, "start": "2024-01-01", "end": "2025-08-31"},
    },
    "events": {"min_history": 0, "exclude_jan1_rounds": False, "past_years": 1, "validation_months": [10, 11, 12]},
    "histories": {"history_years": None, "org_at_t": "last_round"},
}


def rows(ev):
    """(window, split, chosen round) -> (cut, n_history), one per choice."""
    c = ev.explode("choices").unnest("choices")
    return {(r["window"], r["split"], r["round_id"]): (r["cut"], r["n_history"]) for r in c.iter_rows(named=True)}


def test_cut_quarter_person_follow_on():
    ev = E.build_events(make_tables(), PIPELINE)
    assert rows(ev) == {
        ("W1", "train", "R1"): (date(2021, 1, 1), 0),  # R1 on 2021-03-10: cut at the start of 2021Q1
        ("W1", "test", "R2"): (date(2022, 1, 1), 0),
        # R3 is a follow-on of P1 in C1: never a choice.
        ("W1", "test", "R4"): (date(2023, 4, 1), 2),  # R4 on 2023-06-01: history before 2023Q2, R1 and R3
        ("W2", "train", "R4"): (date(2023, 4, 1), 2),  # same choice, another window
    }
    assert ev["event_id"].is_unique().all()
    assert set(ev["event_id"]) == {"W1|P1|2021Q1", "W1|P2|2022Q1", "W1|P1|2023Q2", "W2|P1|2023Q2"}
    assert not {"round_id", "t", "entity_id", "org_id", "is_angel"} & set(ev.columns)  # the answer: in choices only


def with_second_choice(t):
    """P1 also invests in R5 (C3, 2023-05-10, for O1): the same quarter as R4."""
    t = dict(t)
    t["rounds"] = pl.concat(
        [
            t["rounds"],
            pl.DataFrame(
                {"round_id": ["R5"], "company_id": ["C3"], "date": [date(2023, 5, 10)], "stage": ["Seed"]},
            )
            .with_columns(
                pl.lit(3.0).alias("amount"),
                pl.lit("declared").alias("date_quality"),
                schema.quarter_of(pl.col("date")).alias("quarter"),
            )
            .select(t["rounds"].columns)
            .cast(t["rounds"].schema),
        ]
    )
    t["companies"] = pl.concat(
        [
            t["companies"],
            t["companies"].filter(pl.col("company_id") == "C1").with_columns(pl.lit("C3").alias("company_id")),
        ]
    )
    r4 = t["person_rounds"].filter(pl.col("round_id") == "R4")
    t["person_rounds"] = pl.concat(
        [t["person_rounds"], r4.with_columns(pl.lit("R5").alias("round_id"), pl.lit(date(2023, 5, 10)).alias("date"))]
    )
    o4 = t["org_rounds"].filter(pl.col("round_id") == "R4")
    t["org_rounds"] = pl.concat(
        [t["org_rounds"], o4.with_columns(pl.lit("R5").alias("round_id"), pl.lit(date(2023, 5, 10)).alias("date"))]
    )
    return t


def test_choices_of_a_quarter_are_one_event():
    ev = E.build_events(with_second_choice(make_tables()), PIPELINE)
    e = ev.filter(pl.col("event_id") == "W1|P1|2023Q2")
    assert e.height == 1 and e["choices"][0].struct.field("round_id").to_list() == ["R5", "R4"]  # by date
    c = E.chosen(ev).filter(pl.col("event_id") == "W1|P1|2023Q2")
    assert c["round_id"].to_list() == ["R5", "R4"] and (c["cut"] == date(2023, 4, 1)).all()


def test_fund_follow_on_from_org_rounds():
    # O1 already in C2 (without P1, in org_rounds only) before R4: P1's R4 for O1 is a follow-on
    t = make_tables()
    t["rounds"] = t["rounds"].with_columns(pl.col("company_id").replace("C9", "C2"))
    assert {k[2] for k in rows(E.build_events(t, PIPELINE))} == {"R1", "R2"}


def test_filters():
    p = apply_override(PIPELINE, {"events": {"exclude_jan1_rounds": True, "min_history": 1}})
    assert {k[2] for k in rows(E.build_events(make_tables(), p))} == {"R4"}


def test_check_events_catches_cut_after_t():
    ev = E.build_events(make_tables(), PIPELINE)
    late = ev.with_columns(
        pl.col("choices").list.eval(pl.element().struct.with_fields(pl.field("t").dt.offset_by("-1y")))
    )
    with pytest.raises(ValueError, match="cut after t"):
        E.check_events(late)


def test_past_years():
    # W2 (T = 2024) with two training years: 2022 and 2023
    p = apply_override(PIPELINE, {"events": {"past_years": 2}})
    got = rows(E.build_events(make_tables(), p))
    assert got[("W2", "train", "R2")] == (date(2022, 1, 1), 0)
    assert got[("W2", "train", "R4")] == (date(2023, 4, 1), 2)
    assert ("W1", "train", "R1") in got  # 2020-21 for W1


def test_history_counted_in_the_history_window():
    # R4 (cut 2023-04-01) with one year of history: only R3 (2022-05-02) counts, R1 (2021) is too old
    p = apply_override(PIPELINE, {"histories": {"history_years": 1}})
    assert rows(E.build_events(make_tables(), p))[("W1", "test", "R4")] == (date(2023, 4, 1), 1)
    # with min_history 2 the event is gone
    p2 = apply_override(p, {"events": {"min_history": 2}})
    assert ("W1", "test", "R4") not in rows(E.build_events(make_tables(), p2))
