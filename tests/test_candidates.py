from datetime import date

import polars as pl
import pytest

from pipeline import candidates as C
from pipeline import events as E
from pipeline import schema
from pipeline.config import apply_override
from synthetic import make_tables
from test_events import PIPELINE as EVENTS_PIPELINE

PIPELINE = apply_override(
    EVENTS_PIPELINE,
    {
        "candidates": {
            "hard_definition": ["industry_group", "stage"],
            "mandate": ["stage", "country"],
            "train_sampler": {"n_negatives": None, "hard_share": None},
            "eval_sampler": {"n_negatives": None},
        },
        "seeds": {"candidates": 0, "models": 0, "bootstrap": 0},
    },
)


def tables_q2_2023():
    """The synthetic tables plus four rounds in 2023Q2, the quarter of event R4 (P1, C2, Seed, Retail).

    R5 (C1, in P1's portfolio since R1) -> excluded; R6 (C3, Seed) -> hard; R7 (C4, Later,
    Software, after t but same quarter) -> easy; R8 (C5) chosen by P1 too -> excluded from R4's set.
    """
    t = make_tables()
    new = [
        ("R5", "C1", date(2023, 5, 10), "Later"),
        ("R6", "C3", date(2023, 4, 20), "Seed"),
        ("R7", "C4", date(2023, 6, 20), "Later"),
        ("R8", "C5", date(2023, 6, 15), "Early"),
    ]
    t["rounds"] = pl.concat(
        [
            t["rounds"],
            pl.DataFrame(
                {
                    "round_id": [r[0] for r in new],
                    "company_id": [r[1] for r in new],
                    "date": [r[2] for r in new],
                    "stage": [r[3] for r in new],
                    "amount": [None] * 4,
                    "date_quality": ["declared"] * 4,
                },
                schema_overrides={"amount": pl.Float64},
            )
            .with_columns(schema.quarter_of(pl.col("date")).alias("quarter"))
            .select(t["rounds"].columns),
        ]
    )
    t["companies"] = pl.concat(
        [
            t["companies"],
            pl.DataFrame(
                {
                    "company_id": ["C3", "C4", "C5"],
                    "sector": ["X"] * 3,
                    "industry_group": ["Biotech", "Software", "Media"],
                    "industry_code": ["x"] * 3,
                    "verticals": [[], [], []],
                    "country": ["Spain"] * 3,
                    "year_founded": [2020] * 3,
                },
                schema=schema.SCHEMA["companies"],
            ),
        ]
    )
    t["person_rounds"] = pl.concat(
        [
            t["person_rounds"],
            pl.DataFrame(
                {
                    "person_id": ["P1"],
                    "round_id": ["R8"],
                    "date": [date(2023, 6, 15)],
                    "entity_id": ["O1"],
                    "org_id": ["O1"],
                    "is_angel": [False],
                    "is_lead": [False],
                },
                schema=schema.SCHEMA["person_rounds"],
            ),
        ]
    )
    t["people"] = t["people"].with_columns(
        pl.when(pl.col("person_id") == "P1").then(4).otherwise(pl.col("n_other_rounds")).alias("n_other_rounds")
    )
    schema.validate(t)
    return t


def cands(t, pipeline, round_id, window="W1", split="test"):
    ev = E.build_events(t, pipeline).filter(
        pl.col("round_id") == round_id, pl.col("window") == window, pl.col("split") == split
    )
    c = C.build_candidates(ev, t, pipeline)
    return {r["round_id"]: (r["is_chosen"], r["is_hard"]) for r in c.iter_rows(named=True)}


def test_exclusions_and_hard():
    t = tables_q2_2023()
    assert cands(t, PIPELINE, "R4") == {"R4": (True, False), "R6": (False, True), "R7": (False, False)}
    assert cands(t, PIPELINE, "R8") == {"R8": (True, False), "R6": (False, False), "R7": (False, False)}


def test_fund_portfolio_not_candidates():
    """R9 (C9, 2023Q2): O1 invested in C9 in R2 (org_rounds only, not through P1) -> not a candidate of R4."""
    t = tables_q2_2023()
    r9 = (
        t["rounds"]
        .filter(pl.col("round_id") == "R6")
        .with_columns(pl.lit("R9").alias("round_id"), pl.lit("C9").alias("company_id"))
    )
    t["rounds"] = pl.concat([t["rounds"], r9])
    assert "R9" not in cands(t, PIPELINE, "R4")
    t["org_rounds"] = t["org_rounds"].filter(pl.col("round_id") != "R2")
    assert "R9" in cands(t, PIPELINE, "R4")


def test_other_rounds_of_the_chosen_company_are_not_candidates():
    # R9: another round of C2 (the company of the chosen R4) in the same quarter -> left out
    t = tables_q2_2023()
    extra = (
        t["rounds"]
        .filter(pl.col("round_id") == "R4")
        .with_columns(
            pl.lit("R9").alias("round_id"), pl.lit(date(2023, 6, 1)).alias("date"), pl.lit("Early").alias("stage")
        )
    )
    t["rounds"] = pl.concat([t["rounds"], extra])
    assert set(cands(t, PIPELINE, "R4")) == {"R4", "R6", "R7"}
    ev = E.build_events(t, PIPELINE)
    c = C.build_candidates(ev, t, PIPELINE).join(t["rounds"].select("round_id", "company_id"), on="round_id")
    chosen = c.filter(pl.col("is_chosen")).select("event_id", pl.col("company_id").alias("chosen_company"))
    assert (
        c.filter(~pl.col("is_chosen"))
        .join(chosen, on="event_id")
        .filter(pl.col("company_id") == pl.col("chosen_company"))
        .is_empty()
    )


def test_mandate_and_within_mandate_sampling():
    # R4 (C2: Seed, France); R6 (C3: Seed) in France -> in mandate; R7 (C4: Later, Spain) -> not
    t = tables_q2_2023()
    t["companies"] = t["companies"].with_columns(
        pl.when(pl.col("company_id") == "C3").then(pl.lit("France")).otherwise(pl.col("country")).alias("country")
    )
    ev = E.build_events(t, PIPELINE).filter(
        pl.col("round_id") == "R4", pl.col("window") == "W1", pl.col("split") == "test"
    )
    c = C.build_candidates(ev, t, PIPELINE)
    assert dict(c.select("round_id", "in_mandate").iter_rows()) == {"R4": False, "R6": True, "R7": False}
    within = apply_override(PIPELINE, {"candidates": {"eval_sampler": {"n_negatives": 5, "within_mandate": True}}})
    assert C.sample_eval(c, within)["round_id"].to_list() == ["R4", "R6"]
    assert (
        C.sample_eval(c, apply_override(within, {"candidates": {"eval_sampler": {"within_mandate": False}}})).height
        == 3
    )
    alone = c.with_columns(pl.lit(False).alias("in_mandate"))  # no other round in the mandate: the event is left out
    assert C.sample_eval(alone, within).height == 0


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
    c = pl.DataFrame(
        {
            "event_id": ["e"] * 7,
            "round_id": [f"r{i}" for i in range(7)],
            "is_chosen": [True] + [False] * 6,
            "is_hard": [False, True, True, True, False, False, False],
        }
    )
    p = apply_override(PIPELINE, {"candidates": {"train_sampler": {"n_negatives": 4, "hard_share": 0.5}}})
    s = C.sample_train(c, p)
    assert s["is_chosen"].sum() == 1 and s.height == 5 and s["is_hard"].sum() == 2
    assert s.equals(C.sample_train(c, p))  # same seed, same sample
    assert C.sample_train(c, PIPELINE).equals(c)  # n_negatives null: nothing sampled


def many(n_events=3, n_cands=8):
    """n_events events, each with n_cands candidates (the first one chosen)."""
    rows = [(f"e{e}", f"r{i}", i == 0, False) for e in range(n_events) for i in range(n_cands)]
    return pl.DataFrame(rows, schema=["event_id", "round_id", "is_chosen", "is_hard"], orient="row")


def test_sampler_size_and_chosen():
    s = C.sample_negatives(many(), 2, seed=0)
    assert s.group_by("event_id").agg(pl.len(), pl.col("is_chosen").sum()).select(
        pl.col("len").eq(3).all(), pl.col("is_chosen").eq(1).all()
    ).row(0) == (True, True)


def test_sampler_keeps_small_events():
    assert C.sample_negatives(many(), 10, seed=0).equals(many())


def test_sampler_null_keeps_all():
    assert C.sample_negatives(many(), None, seed=0).equals(many())


def test_sampler_stable_across_batches():
    alone = C.sample_negatives(many().filter(pl.col("event_id") == "e1"), 3, seed=0)
    together = C.sample_negatives(many(), 3, seed=0).filter(pl.col("event_id") == "e1")
    assert alone.equals(together)
    assert not together.equals(
        C.sample_negatives(many(), 3, seed=1).filter(pl.col("event_id") == "e1")
    )  # the seed matters


def test_train_equals_eval_with_same_settings():
    p = apply_override(
        PIPELINE, {"candidates": {"train_sampler": {"n_negatives": 3}, "eval_sampler": {"n_negatives": 3}}}
    )
    assert C.sample_train(many(), p).equals(C.sample_eval(many(), p))


def test_batches_apply_eval_sampler():
    from pipeline import evaluation as V

    t = tables_q2_2023()
    p = apply_override(
        PIPELINE,
        {
            "candidates": {"eval_sampler": {"n_negatives": 1}},
            "histories": {
                "org_at_t": "event",
                "org_includes_person": False,
                "network": {"min_shared_rounds": 2, "window_years": 3},
                "market_months": 12,
                "history_years": 3,
            },
            "person_features": {"role_groups": {"partner": ["Partner"]}},
        },
    )
    d = V.build_choice_data(E.build_events(t, p), t, p)[("W1", "test")]
    sizes = d.candidates.group_by("event_id").len()["len"]
    assert sizes.max() == 2 and d.candidates["is_chosen"].sum() == d.events.height


def test_train_sample_is_drawn_from_all_candidates():
    from pipeline import evaluation as V

    t = tables_q2_2023()
    p = apply_override(
        PIPELINE,
        {
            "candidates": {"eval_sampler": {"n_negatives": 1}, "train_sampler": {"n_negatives": None}},
            "histories": {
                "org_at_t": "event",
                "org_includes_person": False,
                "network": {"min_shared_rounds": 2, "window_years": 3},
                "market_months": 12,
                "history_years": 3,
            },
            "person_features": {"role_groups": {"partner": ["Partner"]}},
        },
    )
    d = V.build_choice_data(E.build_events(t, p), t, p)[("W1", "test")]
    full = pl.concat(
        [C.build_candidates(d.events.filter(pl.col("quarter") == q), t, p) for q in d.events["quarter"].unique()]
    )
    trained = pl.concat([b.candidates for b in d.sampled_batches()])
    assert trained.sort("event_id", "round_id").equals(full.sort("event_id", "round_id"))  # not capped by eval_sampler


def test_scoring_view_batches_without_labels():
    from pipeline import evaluation as V

    t = tables_q2_2023()
    p = apply_override(
        PIPELINE,
        {
            "candidates": {"eval_sampler": {"n_negatives": 1}},
            "histories": {
                "org_at_t": "event",
                "org_includes_person": False,
                "network": {"min_shared_rounds": 2, "window_years": 3},
                "market_months": 12,
                "history_years": 3,
            },
            "person_features": {"role_groups": {"partner": ["Partner"]}},
        },
    )
    view = V.build_choice_data(E.build_events(t, p), t, p)[("W1", "test")].for_scoring()
    assert sum(b.candidates.height for b in view.batches()) == view.candidates.height
