from datetime import date

import polars as pl
import pytest

from pipeline import candidates as C
from pipeline import events as E
from pipeline import schema
from pipeline.config import apply_override
from synthetic import make_tables
from test_events import PIPELINE as EVENTS_PIPELINE
from test_histories import event_of

PIPELINE = apply_override(
    EVENTS_PIPELINE,
    {
        "candidates": {
            "train_sampler": {"n_candidates": None},
            "uncompleted": True,
        },
        "seeds": {"candidates": 0, "models": [0], "bootstrap": 0},
    },
)


def tables_q2_2023():
    """The synthetic tables plus four rounds in 2023Q2, the quarter of P1's choice R4 (C2, Seed, Retail).

    R5 (C1, in P1's portfolio since R1) -> excluded; R6 (C3, Seed) and R7 (C4, Later, Software,
    after t but same quarter) -> negatives; R8 (C5, Early, Media) chosen by P1 too -> a second positive of
    the same event (P1 in 2023Q2).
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


def event_with(t, pipeline, round_id, window="W1", split="test"):
    """The event holding the choice ``round_id``."""
    ev = E.build_events(t, pipeline)
    return ev.filter(pl.col("event_id") == event_of(ev, round_id, window, split))


def cands(t, pipeline, round_id, window="W1", split="test"):
    c = C.build_candidates(event_with(t, pipeline, round_id, window, split), t, pipeline)
    return {r["round_id"]: r["is_chosen"] for r in c.iter_rows(named=True)}


def test_exclusions():
    # R4 and R8: both chosen by P1 in 2023Q2, two positives of one event; R5 in P1's portfolio: out
    t = tables_q2_2023()
    want = {"R4": True, "R8": True, "R6": False, "R7": False}
    assert cands(t, PIPELINE, "R4") == want and cands(t, PIPELINE, "R8") == want


def test_fund_portfolio_not_candidates():
    """R9 (C9, 2023Q2): O1 invested in C9 in R2 (org_rounds only, not through P1) -> not a candidate of R4."""
    t = with_r9(tables_q2_2023())
    assert "R9" not in cands(t, PIPELINE, "R4")
    t["org_rounds"] = t["org_rounds"].filter(pl.col("round_id") != "R2")
    assert "R9" in cands(t, PIPELINE, "R4")


def with_r9(t):
    """R9: a round of C9 in 2023Q2 (O1 has been in C9 since R2, 2022)."""
    r9 = (
        t["rounds"]
        .filter(pl.col("round_id") == "R6")
        .with_columns(pl.lit("R9").alias("round_id"), pl.lit("C9").alias("company_id"))
    )
    t["rounds"] = pl.concat([t["rounds"], r9])
    return t


def test_the_portfolio_is_the_org_at_the_cut_not_the_org_of_the_choice():
    """P1 chooses R4 for O2 (a new org; O1 is the org at the cut). C9 is held by O2, not O1: R9 stays a candidate,
    because which org P1 invests for is known only from the answer."""
    t = with_r9(tables_q2_2023())
    t["person_rounds"] = t["person_rounds"].with_columns(
        pl.when(pl.col("round_id") == "R4").then(pl.lit("O2")).otherwise(pl.col("entity_id")).alias("entity_id"),
        pl.when(pl.col("round_id") == "R4").then(pl.lit("O2")).otherwise(pl.col("org_id")).alias("org_id"),
    )
    t["org_rounds"] = t["org_rounds"].with_columns(
        pl.when(pl.col("round_id") == "R2").then(pl.lit("O2")).otherwise(pl.col("org_id")).alias("org_id")
    )
    assert "R9" in cands(t, PIPELINE, "R4")


def test_a_choice_in_the_portfolio_of_the_org_at_the_cut_is_not_a_choice():
    """P1 also invests in R9 as an angel: new for P1, not for O1 (P1's org at the cut, in C9 since R2)."""
    t = with_r9(tables_q2_2023())
    angel = (
        t["person_rounds"]
        .filter(pl.col("round_id") == "R8")
        .with_columns(
            pl.lit("R9").alias("round_id"),
            pl.lit("A1").alias("entity_id"),
            pl.lit(None, dtype=pl.String).alias("org_id"),
            pl.lit(True).alias("is_angel"),
        )
    )
    t["person_rounds"] = pl.concat([t["person_rounds"], angel])
    assert "R9" in E.new_investments(t)["round_id"].to_list()
    assert "R9" not in cands(t, PIPELINE, "R4")
    assert "R9" not in E.chosen(E.build_events(t, PIPELINE))["round_id"].to_list()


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
    assert set(cands(t, PIPELINE, "R4")) == {"R4", "R8", "R6", "R7"}
    ev = E.build_events(t, PIPELINE)
    c = C.build_candidates(ev, t, PIPELINE).join(t["rounds"].select("round_id", "company_id"), on="round_id")
    chosen = c.filter(pl.col("is_chosen")).select("event_id", pl.col("company_id").alias("chosen_company"))
    assert (
        c.filter(~pl.col("is_chosen"))
        .join(chosen, on="event_id")
        .filter(pl.col("company_id") == pl.col("chosen_company"))
        .is_empty()
    )


def test_jan1_rounds_not_candidates():
    t = tables_q2_2023()
    t["rounds"] = t["rounds"].with_columns(
        pl.when(pl.col("round_id") == "R7").then(pl.lit("jan1")).otherwise(pl.col("date_quality")).alias("date_quality")
    )
    p = apply_override(PIPELINE, {"events": {"exclude_jan1_rounds": True}})
    assert set(cands(t, p, "R4")) == {"R4", "R6", "R8"}


def test_stats_and_chosen_once():
    t = tables_q2_2023()
    ev = E.build_events(t, PIPELINE)
    stats = C.candidate_stats(ev, t, PIPELINE)
    assert (stats["n_chosen"] >= 1).all()
    assert stats.filter(pl.col("event_id") == "W1|P1|2023Q2").select("n_candidates", "n_chosen").row(0) == (4, 2)


def test_chosen_missing_raises():
    t = tables_q2_2023()
    ev = E.build_events(t, PIPELINE).with_columns(pl.lit("2030Q1").alias("quarter"))
    with pytest.raises(ValueError, match="each present once"):
        C.candidate_stats(ev, t, PIPELINE)


def test_sampler_keeps_every_chosen_round():
    c = pl.DataFrame(
        {"event_id": ["e"] * 7, "round_id": [f"r{i}" for i in range(7)], "is_chosen": [True, True] + [False] * 5}
    )
    p = apply_override(PIPELINE, {"candidates": {"train_sampler": {"n_candidates": 5}}})
    s = C.sample_train(c, p)
    assert s["is_chosen"].sum() == 2 and s.height == 5  # 2 chosen + 3 negatives: the list size, not the negatives
    assert s.equals(C.sample_train(c, p))  # same seed, same sample
    assert C.sample_train(c, PIPELINE).equals(c)  # n_candidates null: nothing sampled
    only = C.sample_train(c, apply_override(PIPELINE, {"candidates": {"train_sampler": {"n_candidates": 1}}}))
    assert only["is_chosen"].all() and only.height == 2  # more choices than the list: every choice, no negative


def many(n_events=3, n_cands=8):
    """n_events events, each with n_cands candidates (the first one chosen)."""
    rows = [(f"e{e}", f"r{i}", i == 0) for e in range(n_events) for i in range(n_cands)]
    return pl.DataFrame(rows, schema=["event_id", "round_id", "is_chosen"], orient="row")


def test_sampler_keeps_small_events():
    assert C.sample_candidates(many(), 10, seed=0).equals(many())


def test_sampler_stable_across_batches():
    alone = C.sample_candidates(many().filter(pl.col("event_id") == "e1"), 4, seed=0)
    together = C.sample_candidates(many(), 4, seed=0).filter(pl.col("event_id") == "e1")
    assert alone.equals(together)
    assert not together.equals(
        C.sample_candidates(many(), 4, seed=1).filter(pl.col("event_id") == "e1")
    )  # the seed matters


def test_train_sample_is_drawn_from_all_candidates():
    from pipeline import evaluation as V

    t = tables_q2_2023()
    p = apply_override(
        PIPELINE,
        {
            "candidates": {"train_sampler": {"n_candidates": 2}},
            "histories": {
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
    assert d.candidates.sort("event_id", "round_id").equals(full.sort("event_id", "round_id"))  # what is scored
    trained = pl.concat([b.candidates for b in d.sampled_batches()])
    assert trained.join(full, on=full.columns, how="anti").is_empty()
    n = trained.group_by("event_id").agg(pl.len(), pl.col("is_chosen").sum())
    assert (n["len"] <= n["is_chosen"].clip(lower_bound=2)).all() and n["is_chosen"].sum() == full["is_chosen"].sum()


def test_scoring_view_batches_without_labels():
    from pipeline import evaluation as V

    t = tables_q2_2023()
    p = apply_override(
        PIPELINE,
        {
            "histories": {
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


def with_uncompleted(t):
    """Uncompleted rounds in 2023Q2: U1 (C6), U2 (C1, in P1's portfolio), U3 (C7, P1 in talks)."""
    new = [("U1", "C6"), ("U2", "C1"), ("U3", "C7")]
    r6 = t["rounds"].filter(pl.col("round_id") == "R6")
    t["uncompleted_rounds"] = pl.concat(
        [
            r6.with_columns(pl.lit(r).alias("round_id"), pl.lit(c).alias("company_id"), pl.lit(3.0).alias("amount"))
            for r, c in new
        ]
    )
    c3 = t["companies"].filter(pl.col("company_id") == "C3")
    t["companies"] = pl.concat([t["companies"], *[c3.with_columns(company_id=pl.lit(c)) for c in ("C6", "C7")]])
    t["uncompleted_people"] = pl.DataFrame({"person_id": ["P1"], "round_id": ["U3"]})
    # the fixture's R5 is a round of C1 in the quarter: move it so that U2 is the only one of C1 there
    t["rounds"] = t["rounds"].filter(pl.col("round_id") != "R5")
    schema.validate(t)
    return t


def test_uncompleted_rounds_are_negatives_only():
    t = with_uncompleted(tables_q2_2023())
    # U1 in; U2 out (portfolio); U3 out (P1 was in talks for it)
    assert cands(t, PIPELINE, "R4") == {"R4": True, "R8": True, "R6": False, "R7": False, "U1": False}
    off = apply_override(PIPELINE, {"candidates": {"uncompleted": False}})
    assert set(cands(t, off, "R4")) == {"R4", "R8", "R6", "R7"}
    # training draws from the same candidates
    full = C.build_candidates(event_with(t, PIPELINE, "R4"), t, PIPELINE)
    assert "U1" in C.sample_train(full, PIPELINE)["round_id"].to_list()
    # the choices do not change
    without = {
        **t,
        "uncompleted_rounds": t["uncompleted_rounds"].clear(),
        "uncompleted_people": t["uncompleted_people"].clear(),
    }
    assert E.build_events(t, PIPELINE).equals(E.build_events(without, PIPELINE))


def test_uncompleted_rounds_never_enter_what_describes_the_past():
    """Histories, market shares and reference cuts are the same with and without them; the candidates that are in both
    keep every feature."""
    from pipeline import evaluation as V
    from pipeline.features.match import match_features, reference_cuts
    from synthetic import RANDOM_PIPELINE, make_random_tables

    t = make_random_tables()
    bare = {
        **t,
        "uncompleted_rounds": t["uncompleted_rounds"].clear(),
        "uncompleted_people": t["uncompleted_people"].clear(),
    }
    p = RANDOM_PIPELINE
    ev = E.build_events(t, p)
    a, b = (V.build_choice_data(ev, x, p)[("W1", "test")] for x in (t, bare))
    ids = a.events["event_id"]
    for source in ("person", "org", "network", "market"):
        assert a.histories.frame(source, ids).equals(b.histories.frame(source, ids))
    assert reference_cuts(t, 2022) == reference_cuts(bare, 2022)
    open_ids = t["uncompleted_rounds"]["round_id"]
    assert a.candidates["round_id"].is_in(open_ids.implode()).any()
    fa, fb = (match_features(x.candidates, x.events, x.tables, p, x.histories) for x in (a, b))
    assert fa.filter(~pl.col("round_id").is_in(open_ids.implode())).equals(fb)
