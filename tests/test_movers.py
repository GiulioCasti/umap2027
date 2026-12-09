from datetime import date

import polars as pl

from pipeline import events as E
from pipeline import schema
from pipeline.config import apply_override

S = schema.SCHEMA
CUT = date(2022, 1, 1)
PIPELINE = {"histories": {"org_at_t": "last_round", "history_years": 3}, "events": {"twin_share": 0.5}}

# P1: rounds with O3 (2019) and O1 (2020, 2021), one as angel, one with O2 after the cut: org at the cut O1.
# P3: one round with O2 in 2016: org at the cut O2. P4: only angel rounds: no org at the cut.
PERSON_ROUNDS = [
    ("P1", "R8", date(2019, 1, 1), "O3"),
    ("P1", "R1", date(2020, 3, 1), "O1"),
    ("P1", "R2", date(2021, 5, 1), "O1"),
    ("P1", "R3", date(2021, 6, 1), None),
    ("P1", "R6", date(2022, 2, 1), "O2"),
    ("P3", "R5", date(2016, 4, 1), "O2"),
    ("P4", "R4", date(2021, 4, 1), None),
]
# O1 in R1 and R2; O2 also in R1; both in R7, after the cut.
ORG_ROUNDS = [
    ("O1", "R1", date(2020, 3, 1)),
    ("O1", "R2", date(2021, 5, 1)),
    ("O2", "R1", date(2020, 3, 1)),
    ("O1", "R7", date(2022, 3, 1)),
    ("O2", "R7", date(2022, 3, 1)),
]
# event, person, its choices (round, org; None = as an angel)
EVENTS = [
    ("E1", "P1", [("R30", "O2")]),
    ("E2", "P1", [("R31", "O1")]),
    ("E3", "P3", [("R32", "O1")]),
    ("E4", "P1", [("R33", None)]),
    ("E5", "P1", [("R34", "O2"), ("R35", "O1")]),
    ("E6", "P1", [("R36", "O3")]),
    ("E7", "P4", [("R37", "O1")]),
]


def tables(person_rounds=PERSON_ROUNDS, org_rounds=ORG_ROUNDS):
    pr = pl.DataFrame(
        [(p, r, d, "A" if o is None else o, o, o is None, False) for p, r, d, o in person_rounds],  # entity_id, org_id
        schema=S["person_rounds"],
        orient="row",
    )
    orr = pl.DataFrame([(o, r, d, [], False) for o, r, d in org_rounds], schema=S["org_rounds"], orient="row")
    return {"person_rounds": pr, "org_rounds": orr, "affiliations": pl.DataFrame(schema=S["affiliations"])}


def events(rows=EVENTS):
    def choice(r, o):
        return {"round_id": r, "company_id": "C", "t": date(2022, 2, 1), "entity_id": o or "A", "org_id": o,
                "is_angel": o is None}  # fmt: skip

    return pl.DataFrame(
        {
            "event_id": [e for e, _, _ in rows],
            "person_id": [p for _, p, _ in rows],
            "cut": [CUT] * len(rows),
            "quarter": ["2022Q1"] * len(rows),
            "choices": [[choice(r, o) for r, o in cs] for _, _, cs in rows],
        },
        schema_overrides={"choices": pl.List(pl.Struct(E.CHOICE_SCHEMA))},
    )


def kinds(m):
    return {
        (r["event_id"], r["round_id"]): (r["kind"], r["prev_org_id"], r["prev_shared"]) for r in m.iter_rows(named=True)
    }


def test_movers():
    m = E.movers(events(), tables(), PIPELINE)
    assert m.columns == ["event_id", "round_id", "kind", "prev_org_id", "prev_shared"]
    assert kinds(m) == {
        # O2 joined one of O1's two rounds in the 3 years before the cut (R1): half, a twin fund
        ("E1", "R30"): ("twin", "O1", 0.5),
        ("E2", "R31"): ("stayer", "O1", 1.0),
        # P3's org at the cut: O2 (2016, no time limit); O1 is new for P3 and joined O2's only round
        ("E3", "R32"): ("twin", "O2", 1.0),
        ("E4", "R33"): ("other", "O1", None),  # an angel choice
        ("E5", "R34"): ("twin", "O1", 0.5),  # each choice of the event on its own
        ("E5", "R35"): ("stayer", "O1", 1.0),
        ("E6", "R36"): ("other", "O1", 0.0),  # O3: already used by P1 (2019)
        ("E7", "R37"): ("other", None, None),  # no org at the cut
    }


def test_movers_twin_share():
    p = apply_override(PIPELINE, {"events": {"twin_share": 0.75}})
    got = kinds(E.movers(events(), tables(), p))
    assert got[("E1", "R30")] == ("mover", "O1", 0.5)
    assert got[("E3", "R32")][0] == "twin"


def test_movers_ignore_the_future_and_the_chosen_rounds():
    # a round with O2 after the cut (R6) neither makes O2 "already used" nor changes the org at the cut
    pr = PERSON_ROUNDS + [("P3", "R10", date(2022, 6, 1), "O9")]
    assert kinds(E.movers(events(), tables(pr), PIPELINE)) == kinds(E.movers(events(), tables(), PIPELINE))


def test_movers_without_org_at_the_cut():
    p = apply_override(PIPELINE, {"histories": {"org_at_t": "affiliation"}})  # no affiliations: no org at the cut
    assert {k for k, _, _ in kinds(E.movers(events(), tables(), p)).values()} == {"other"}
