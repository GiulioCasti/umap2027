from datetime import date

import polars as pl
import pytest

from pipeline import events as E
from pipeline.config import apply_override
from pipeline.person_features import build_person_features, check_person_features
from synthetic import make_tables
from test_histories import PIPELINE as HISTORIES_PIPELINE
from test_histories import event_of

PIPELINE = apply_override(
    HISTORIES_PIPELINE,
    {"person_features": {"role_groups": {"partner": ["Partner"], "investment": ["Principal"], "junior": ["Analyst"]}}},
)


def features(p, round_id="R4", window="W1", split="test"):
    t = make_tables()
    ev = E.build_events(t, p)
    f = build_person_features(ev, t, p)
    return f.filter(pl.col("event_id") == event_of(ev, round_id, window, split)).row(0, named=True)


def test_features_at_quarter():
    # P1 in 2023Q2 (chose R4): past rounds R1, R3; org at the cut O1 (R3); Principal at O1 since 2015 (the
    # undated Partner row is never used); O1 measured at 2022, not 2023
    f = features(PIPELINE)
    assert f["investor_type"] == "Venture Capital"
    assert f["n_past_rounds"] == 2
    assert f["years_since_last"] == pytest.approx((date(2023, 4, 1) - date(2022, 5, 2)).days / 365.25)
    assert f["role_group"] == "investment"
    assert f["org_size"] == 14


def test_angel_has_no_org_measures():
    f = features(PIPELINE, round_id="R2")  # P2, only as an angel: no org at the cut
    assert f["investor_type"] == "Angel (individual)"
    assert f["org_size"] is None and f["n_past_rounds"] == 0
    assert f["role_group"] is None  # no org: no role group at all


def test_org_without_datable_role_is_unknown():
    # the Principal position starts in 2024, after the cut: only the undated Partner row is left
    p = apply_override(PIPELINE, {})
    t = make_tables()
    t["affiliations"] = t["affiliations"].with_columns(pl.col("start_year").replace(2015, 2024))
    ev = E.build_events(t, p)
    f = build_person_features(ev, t, p)
    row = f.filter(pl.col("event_id") == event_of(ev, "R4")).row(0, named=True)
    assert row["role_group"] == "unknown"


def test_check_rejects_late_information():
    bad = pl.DataFrame(
        {
            "event_id": ["e"],
            "cut": [date(2023, 6, 1)],
            "_last": [date(2023, 6, 1)],
            "start_year": [2023],
            "_org_year": [2023],
            "role_group": ["partner"],
            "org_at_t": ["O1"],
        }
    )
    with pytest.raises(ValueError, match="last round not before.*role started.*org measures"):
        check_person_features(bad)


def test_investor_type_at_the_cut_not_from_the_choice():
    # P1 (org at the cut O1) chooses R4 as an angel: still a VC at the cut
    t = make_tables()
    r4 = pl.col("round_id") == "R4"
    t["person_rounds"] = t["person_rounds"].with_columns(
        pl.when(r4).then(None).otherwise(pl.col("org_id")).alias("org_id"),
        (pl.col("is_angel") | r4).alias("is_angel"),
    )
    ev = E.build_events(t, PIPELINE)
    f = build_person_features(ev, t, PIPELINE).filter(pl.col("event_id") == event_of(ev, "R4")).row(0, named=True)
    assert f["investor_type"] == "Venture Capital" and f["org_at_t"] == "O1"
