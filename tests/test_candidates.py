from datetime import date

import polars as pl
import pytest

from p1pipe import candidates as C
from p1pipe import events as E
from p1pipe import schema
from p1pipe.config import apply_override
from synthetic import make_tables
from test_events import PIPELINE as EVENTS_PIPELINE

PIPELINE = apply_override(
    EVENTS_PIPELINE,
    {"candidates": {"hard_definition": ["industry_group", "stage"], "train_sampler": {"n_negatives": None, "hard_share": None, "seed": 0}}},
)


def tables_q2_2023():
    """The synthetic tables plus four rounds in 2023Q2, the quarter of event R4 (P1, C2, Seed, Retail).

    R5 (C1, in P1's portfolio since R1) -> excluded; R6 (C3, Seed) -> hard; R7 (C4, Later,
    Software, after t but same quarter) -> easy; R8 (C5) chosen by P1 too -> excluded from R4's set.
    """
    t = make_tables()
    new = [("R5", "C1", date(2023, 5, 10), "Later"), ("R6", "C3", date(2023, 4, 20), "Seed"),
           ("R7", "C4", date(2023, 6, 20), "Later"), ("R8", "C5", date(2023, 6, 15), "Early")]
    t["rounds"] = pl.concat([t["rounds"], pl.DataFrame(
        {"round_id": [r[0] for r in new], "company_id": [r[1] for r in new], "date": [r[2] for r in new],
         "stage": [r[3] for r in new], "amount": [None] * 4, "date_quality": ["declared"] * 4},
        schema_overrides={"amount": pl.Float64},
    ).with_columns(schema.quarter_of(pl.col("date")).alias("quarter")).select(t["rounds"].columns)])
    t["companies"] = pl.concat([t["companies"], pl.DataFrame(
        {"company_id": ["C3", "C4", "C5"], "sector": ["X"] * 3, "industry_group": ["Biotech", "Software", "Media"],
         "industry_code": ["x"] * 3, "verticals": [[], [], []], "country": ["Spain"] * 3,
         "year_founded": [2020] * 3}, schema=schema.SCHEMA["companies"])])
    t["person_rounds"] = pl.concat([t["person_rounds"], pl.DataFrame(
        {"person_id": ["P1"], "round_id": ["R8"], "date": [date(2023, 6, 15)], "entity_id": ["O1"], "org_id": ["O1"],
         "is_angel": [False], "is_lead": [False]}, schema=schema.SCHEMA["person_rounds"])])
    t["people"] = t["people"].with_columns(pl.when(pl.col("person_id") == "P1").then(4).otherwise(pl.col("n_other_rounds")).alias("n_other_rounds"))
    schema.validate(t)
    return t


def cands(t, pipeline, round_id, window="W1", split="test"):
    ev = E.build_events(t, pipeline).filter(pl.col("round_id") == round_id, pl.col("window") == window, pl.col("split") == split)
    c = C.build_candidates(ev, t, pipeline)
    return {r["round_id"]: (r["is_chosen"], r["is_hard"]) for r in c.iter_rows(named=True)}


def test_exclusions_and_hard():
    t = tables_q2_2023()
    assert cands(t, PIPELINE, "R4") == {"R4": (True, False), "R6": (False, True), "R7": (False, False)}
    assert cands(t, PIPELINE, "R8") == {"R8": (True, False), "R6": (False, False), "R7": (False, False)}


def test_portfolio_follows_the_cut():
    # With history_cut T the portfolio is cut at 1 Jan 2022 (W1 test): C1 (R1, 2021) is still held,
    # so R5 stays out; for W2 train (cut 1 Jan 2023) too.
    t = tables_q2_2023()
    p = apply_override(PIPELINE, {"history_cut": "T"})
    assert "R5" not in cands(t, p, "R4")
    assert "R5" not in cands(t, p, "R4", window="W2", split="train")


def test_jan1_rounds_not_candidates():
    t = tables_q2_2023()
    t["rounds"] = t["rounds"].with_columns(
        pl.when(pl.col("round_id") == "R7").then(pl.lit("jan1")).otherwise(pl.col("date_quality")).alias("date_quality")
    )
    p = apply_override(PIPELINE, {"events": {"exclude_jan1_rounds": True}})
    assert set(cands(t, p, "R4")) == {"R4", "R6"}


def test_stats_and_chosen_once():
    t = tables_q2_2023()
    ev = E.build_events(t, PIPELINE)
    stats = C.candidate_stats(ev, t, PIPELINE)
    assert (stats["n_chosen"] == 1).all()
    assert stats.filter(pl.col("event_id") == "W1|P1|R4")["n_candidates"].item() == 3


def test_chosen_missing_raises():
    t = tables_q2_2023()
    ev = E.build_events(t, PIPELINE).with_columns(pl.lit("2030Q1").alias("quarter"))
    with pytest.raises(ValueError, match="exactly once"):
        C.candidate_stats(ev, t, PIPELINE)


def test_sampler_keeps_chosen_and_quota():
    c = pl.DataFrame({"event_id": ["e"] * 7, "round_id": [f"r{i}" for i in range(7)],
                      "is_chosen": [True] + [False] * 6, "is_hard": [False, True, True, True, False, False, False]})
    p = apply_override(PIPELINE, {"candidates": {"train_sampler": {"n_negatives": 4, "hard_share": 0.5}}})
    s = C.sample_train(c, p)
    assert s["is_chosen"].sum() == 1 and s.height == 5 and s["is_hard"].sum() == 2
    assert s.equals(C.sample_train(c, p))  # same seed, same sample
    assert C.sample_train(c, PIPELINE).equals(c)  # n_negatives null: nothing sampled
