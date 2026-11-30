import math

import polars as pl
import pytest

from pipeline import events as E
from pipeline.config import apply_override
from pipeline.features.match import PRIOR_EPS, check_reference, match_features, round_attributes
from synthetic import make_tables
from test_histories import PIPELINE as HISTORIES_PIPELINE

PIPELINE = apply_override(HISTORIES_PIPELINE, {
    "histories": {"market_months": 24},
    "features": {"match": {"sources": ["person", "org"], "alpha": 2.0, "decays": [0.0, 0.5]}},
})


def attrs(year):
    return {r["round_id"]: r for r in round_attributes(make_tables(), year).iter_rows(named=True)}


def test_attributes_see_only_rounds_before_the_reference_date():
    # before 2022 only R1 (Italy, 1.5) exists: France is "other", every amount >= 1.5 is in the top quintile
    a = attrs(2022)
    assert a["R2"]["country"] == "other" and a["R1"]["country"] == "Italy"
    assert a["R4"]["size"] == "4" and a["R2"]["size"] == "na"
    assert attrs(2023)["R2"]["country"] == "France"        # R2 (2022-01-01) is now in the past
    assert (a["R1"]["age"], a["R2"]["age"]) == ("2", "-1")  # 2021 - 2019; unknown founding year


def test_match_columns():
    # event: P1 in R4 (2023-06-01); person history R1, R3 (both Software); market [2021-06-01,
    # 2023-06-01) = R2 (Retail), R3 (Software)
    t = make_tables()
    ev = E.build_events(t, PIPELINE).filter(pl.col("window") == "W1", pl.col("split") == "test", pl.col("round_id") == "R4")
    cands = pl.DataFrame({"event_id": ev["event_id"].to_list() * 2, "round_id": ["R1", "R4"]})
    f = {r["round_id"]: r for r in match_features(cands, ev, t, PIPELINE).iter_rows(named=True)}
    p_sw = (1 + PRIOR_EPS * 2) / (2 * (1 + PRIOR_EPS * 2))   # 2 sector values in the data
    assert f["R1"]["match_market_sector"] == pytest.approx(math.log(p_sw), rel=1e-6)
    assert f["R1"]["match_person_sector"] == pytest.approx(math.log((2 + 2 * p_sw) / 4), rel=1e-6)
    assert f["R4"]["match_person_sector"] == pytest.approx(math.log(2 * (1 - p_sw) / 4), rel=1e-6)   # Retail: never in the history
    assert f["R1"]["match_person_sector_d0.5"] == pytest.approx(f["R1"]["match_person_sector"], rel=1e-6)  # all weight on one value
    # O1's history without P1's rounds: only R2 (Retail)
    assert f["R4"]["match_org_sector"] > f["R1"]["match_org_sector"]


def test_check_reference():
    t = make_tables()
    check_reference(t, 2022)                               # cuts of 2022 use only R1

