from datetime import date

import polars as pl
import pytest

from p1pipe import events as E
from p1pipe.config import apply_override
from p1pipe.person_features import build_person_features, check_person_features
from synthetic import make_tables
from test_histories import PIPELINE as HISTORIES_PIPELINE

PIPELINE = apply_override(HISTORIES_PIPELINE, {"person_features": {"role_groups": {
    "partner": ["Partner"], "investment": ["Principal"], "junior": ["Analyst"]}}})


def features(p, round_id="R4", window="W1", split="test"):
    t = make_tables()
    ev = E.build_events(t, p)
    f = build_person_features(ev, t, p)
    eid = ev.filter(pl.col("window") == window, pl.col("split") == split, pl.col("round_id") == round_id)["event_id"].item()
    return f.filter(pl.col("event_id") == eid).row(0, named=True)


def test_features_at_quarter():
    # P1 in R4 (2023-06-01) for O1: past rounds R1, R3; Principal at O1 since 2015 (the
    # undated Partner row is never used); O1 measured at 2022, not 2023
    f = features(PIPELINE)
    assert f["investor_type"] == "Venture Capital"
    assert f["n_past_rounds"] == 2
    assert f["years_since_last"] == pytest.approx((date(2023, 4, 1) - date(2022, 5, 2)).days / 365.25)
    assert (f["role"], f["role_group"]) == ("Principal", "investment")
    assert f["org_size"] == 14


def test_features_cut_T():
    # W1 test cut 2022-01-01: one past round, O1 measured at 2021
    f = features(apply_override(PIPELINE, {"history_cut": "T"}))
    assert f["n_past_rounds"] == 1 and f["org_size"] == 10


def test_angel_has_no_org_measures():
    f = features(PIPELINE, round_id="R2")                   # P2 as angel, 2022-01-01: W1 test
    assert f["investor_type"] == "Angel (individual)"
    assert f["role"] is None and f["org_size"] is None and f["n_past_rounds"] == 0
    assert f["role_group"] is None                          # no org: no role group at all


def test_org_without_datable_role_is_unknown():
    # the Principal position starts in 2024, after the cut: only the undated Partner row is left
    p = apply_override(PIPELINE, {})
    t = make_tables()
    t["affiliations"] = t["affiliations"].with_columns(pl.col("start_year").replace(2015, 2024))
    ev = E.build_events(t, p)
    f = build_person_features(ev, t, p).join(ev.select("event_id", "round_id", "split", "window"), on="event_id")
    row = f.filter(pl.col("window") == "W1", pl.col("split") == "test", pl.col("round_id") == "R4").row(0, named=True)
    assert (row["role"], row["role_group"]) == (None, "unknown")


def test_check_rejects_late_information():
    bad = pl.DataFrame({"event_id": ["e"], "cut": [date(2023, 6, 1)], "_last": [date(2023, 6, 1)],
                        "start_year": [2023], "_org_year": [2023], "role": ["Partner"], "role_group": ["partner"], "org_at_t": ["O1"]})
    with pytest.raises(ValueError, match="last round not before.*role started.*org measures"):
        check_person_features(bad)
