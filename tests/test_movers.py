from datetime import date

import polars as pl

from pipeline import events as E
from pipeline import schema
from pipeline.config import apply_override

S = schema.SCHEMA
CUT = date(2022, 1, 1)
PIPELINE = {"histories": {"org_at_t": "event", "history_years": 3}}

# P1: two rounds with O1, one as angel, one with O2 after the cut. P3: one round with O2 in 2016.
PERSON_ROUNDS = [
    ("P1", "R1", date(2020, 3, 1), "O1"),
    ("P1", "R2", date(2021, 5, 1), "O1"),
    ("P1", "R3", date(2021, 6, 1), None),
    ("P1", "R6", date(2022, 2, 1), "O2"),
    ("P3", "R5", date(2016, 4, 1), "O2"),
]
# O1 in R1 and R2; O2 also in R1; both in R7, after the cut.
ORG_ROUNDS = [
    ("O1", "R1", date(2020, 3, 1)),
    ("O1", "R2", date(2021, 5, 1)),
    ("O2", "R1", date(2020, 3, 1)),
    ("O1", "R7", date(2022, 3, 1)),
    ("O2", "R7", date(2022, 3, 1)),
]
EVENTS = [("E1", "P1", "O2"), ("E2", "P1", "O1"), ("E3", "P3", "O1"), ("E4", "P1", None)]


def tables(person_rounds=PERSON_ROUNDS, org_rounds=ORG_ROUNDS):
    pr = pl.DataFrame(
        [(p, r, d, "A" if o is None else o, o, o is None, False) for p, r, d, o in person_rounds],  # entity_id, org_id
        schema=S["person_rounds"],
        orient="row",
    )
    orr = pl.DataFrame([(o, r, d, [], False) for o, r, d in org_rounds], schema=S["org_rounds"], orient="row")
    return {"person_rounds": pr, "org_rounds": orr, "affiliations": pl.DataFrame(schema=S["affiliations"])}


def events(rows=EVENTS):
    return pl.DataFrame(
        [(e, p, CUT, o, "A" if o is None else o, o is None) for e, p, o in rows],
        schema={
            "event_id": pl.String,
            "person_id": pl.String,
            "cut": pl.Date,
            "org_id": pl.String,
            "entity_id": pl.String,
            "is_angel": pl.Boolean,
        },
        orient="row",
    )


def rows(m):
    return {r["event_id"]: (r["is_mover"], r["prev_org_id"], r["prev_shared"]) for r in m.iter_rows(named=True)}


def test_movers():
    m = E.movers(events(), tables(), PIPELINE)
    assert m.columns == ["event_id", "is_mover", "prev_org_id", "prev_shared"]
    assert m["event_id"].to_list() == ["E1", "E2", "E3", "E4"]
    assert rows(m) == {
        "E1": (True, "O1", 0.5),  # O1 in R1 and R2, O2 also in R1; R6 and R7 after the cut do not count
        "E2": (False, None, None),  # already invested with O1
        "E3": (False, None, None),  # the round with O2 is from 2016, outside the 3 years
        "E4": (False, None, None),  # angel: no org
    }


def test_movers_history_years():
    p = apply_override(PIPELINE, {"histories": {"history_years": None}})
    assert rows(E.movers(events(), tables(), p))["E3"] == (
        True,
        "O2",
        1.0,
    )  # O2's only round before the cut, R1, has O1


def test_movers_null_org():
    p = apply_override(PIPELINE, {"histories": {"org_at_t": "affiliation"}})  # no affiliations: no org at t
    assert set(rows(E.movers(events(), tables(), p)).values()) == {(False, None, None)}


def test_movers_prev_org_latest():
    pr = PERSON_ROUNDS + [("P1", "R8", date(2021, 5, 1), "O3")]  # same date as R2 (O1): the smallest id wins
    assert rows(E.movers(events([("E5", "P1", "O9")]), tables(pr), PIPELINE))["E5"] == (True, "O1", 0.0)


def test_movers_prev_shared_without_org_rounds():
    pr = PERSON_ROUNDS + [("P4", "R9", date(2021, 2, 1), "O5")]  # O5 has no row in org_rounds
    assert rows(E.movers(events([("E6", "P4", "O1")]), tables(pr), PIPELINE))["E6"] == (True, "O5", None)


def test_movers_ignores_future():
    pr = PERSON_ROUNDS + [("P3", "R10", date(2022, 6, 1), "O9")]
    assert rows(E.movers(events(), tables(pr), PIPELINE)) == rows(E.movers(events(), tables(), PIPELINE))


def test_movers_angel_never_mover_with_an_affiliation():
    # with org_at_t: affiliation the angel event E4 gets P1's org O2 (no round with it before the cut,
    # rounds with O1 in the window): it would be a mover, but an angel never is
    p = apply_override(PIPELINE, {"histories": {"org_at_t": "affiliation"}})
    t = tables()
    t["affiliations"] = pl.DataFrame(
        [("P1", "O2", 2015, None, "declared", "Partner")], schema=S["affiliations"], orient="row"
    )
    assert rows(E.movers(events(), t, p))["E4"] == (False, None, None)


def test_movers_stayer_outside_window():
    pr = PERSON_ROUNDS + [("P7", "R11", date(2015, 1, 1), "O1"), ("P7", "R12", date(2021, 1, 1), "O2")]
    assert rows(E.movers(events([("E7", "P7", "O1")]), tables(pr), PIPELINE))["E7"] == (
        False,
        None,
        None,
    )  # O1 in 2015: not new
