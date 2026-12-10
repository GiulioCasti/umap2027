from datetime import date

import polars as pl
import pytest

from pipeline import events as E
from pipeline import schema
from pipeline.config import apply_override
from pipeline.histories import Histories
from synthetic import make_tables
from test_events import PIPELINE as EVENTS_PIPELINE

PIPELINE = apply_override(
    EVENTS_PIPELINE,
    {
        "histories": {
            "org_at_t": "last_round",
            "org_includes_person": False,
            "network": {"min_shared_rounds": 2, "window_years": 3},
            "market_months": 12,
            "history_years": None,
        }
    },
)


def tables_with_coinvestor():
    """Synthetic tables plus P3, who co-invests with P1 in R1 and R3, and invests alone in
    R9 (2022-09-01, before R4's choice) and R10 (2023-08-01, after it)."""
    t = make_tables()
    extra = [("R9", "C1", date(2022, 9, 1)), ("R10", "C1", date(2023, 8, 1))]
    t["rounds"] = pl.concat(
        [
            t["rounds"],
            pl.DataFrame(
                {
                    "round_id": [r[0] for r in extra],
                    "company_id": [r[1] for r in extra],
                    "date": [r[2] for r in extra],
                    "stage": ["Seed", "Seed"],
                    "amount": [None, None],
                    "date_quality": ["declared"] * 2,
                },
                schema_overrides={"amount": pl.Float64},
            )
            .with_columns(schema.quarter_of(pl.col("date")).alias("quarter"))
            .select(t["rounds"].columns),
        ]
    )
    p3 = [("R1", date(2021, 3, 10)), ("R3", date(2022, 5, 2)), ("R9", date(2022, 9, 1)), ("R10", date(2023, 8, 1))]
    t["person_rounds"] = pl.concat(
        [
            t["person_rounds"],
            pl.DataFrame(
                {
                    "person_id": ["P3"] * 4,
                    "round_id": [r[0] for r in p3],
                    "date": [r[1] for r in p3],
                    "entity_id": ["A3"] * 4,
                    "org_id": [None] * 4,
                    "is_angel": [True] * 4,
                    "is_lead": [False, False, True, False],
                },
                schema=schema.SCHEMA["person_rounds"],
            ),
        ]
    )
    # as investors: A3 (P3's angel entity) in its four rounds, O2 only in R1
    t["org_rounds"] = pl.concat(
        [
            t["org_rounds"],
            pl.DataFrame(
                {
                    "org_id": ["A3"] * 4 + ["O2"],
                    "round_id": [r[0] for r in p3] + ["R1"],
                    "date": [r[1] for r in p3] + [date(2021, 3, 10)],
                    "fund_ids": [[]] * 5,
                    "is_lead": [False, False, True, False, False],
                },
                schema=schema.SCHEMA["org_rounds"],
            ),
        ]
    )
    return t


def event_of(ev, round_id, window="W1", split="test"):
    """The event holding the choice ``round_id`` in ``window``/``split``."""
    c = ev.explode("choices").unnest("choices")
    return c.filter(pl.col("window") == window, pl.col("split") == split, pl.col("round_id") == round_id)[
        "event_id"
    ].item()


def history(p, source, window="W1", split="test", round_id="R4"):
    t = tables_with_coinvestor()
    ev = E.build_events(t, p)
    return set(Histories(ev, t, p).get(source, event_of(ev, round_id, window, split))["round_id"])


def test_four_sources_cut_at_quarter():
    # event: P1 in 2023Q2 (chose R4 on 2023-06-01); cut 2023-04-01; P1's org at the cut: O1 (R3, its last round)
    assert history(PIPELINE, "person") == {"R1", "R3"}
    assert history(PIPELINE, "org") == {"R2"}  # O1's rounds before t, without P1's own
    assert history(PIPELINE, "network") == {"R9"}  # A3: 2 shared rounds in 3 years; shared ones out, R10 after t
    assert history(PIPELINE, "market") == {"R3", "R9"}  # rounds in [2022-04-01, 2023-04-01)


def test_investor_network():
    # A3 shares R1 and R3 with P1 -> its R9; O1 (P1's own org) also shares both but never counts;
    # O2 shares only R1
    p1 = apply_override(PIPELINE, {"histories": {"network": {"min_shared_rounds": 1}}})
    assert history(p1, "network") == {"R9"}  # O2 has no other round; O1 still out


def test_angel_through_group_has_the_group_in_network():
    # P1 invests through a group of angels O1 (adapter, angel_group: network): angel, no entity,
    # no org -> O1 is no longer "the investor P1 acts for" and its R2 enters P1's network
    p = PIPELINE
    t = tables_with_coinvestor()
    p1 = pl.col("person_id") == "P1"
    t["person_rounds"] = t["person_rounds"].with_columns(
        pl.when(p1).then(None).otherwise(pl.col("entity_id")).alias("entity_id"),
        pl.when(p1).then(None).otherwise(pl.col("org_id")).alias("org_id"),
        (pl.col("is_angel") | p1).alias("is_angel"),
    )
    ev = E.build_events(t, p)
    eid = event_of(ev, "R4")
    H = Histories(ev, t, p)
    assert set(H.get("network", eid)["round_id"]) == {"R2", "R9"}
    assert H.get("org", eid).height == 0


def with_org_round(t, org_id, round_id, day):
    """``t`` with ``org_id`` also an investor in ``round_id`` (dated ``day``)."""
    row = {"org_id": [org_id], "round_id": [round_id], "date": [day], "fund_ids": [[]], "is_lead": [False]}
    t["org_rounds"] = pl.concat([t["org_rounds"], pl.DataFrame(row, schema=schema.SCHEMA["org_rounds"])])
    return t


def test_org_coinvestors():
    # R4's cut is 2023-04-01 and P1's org at the cut is O1, with R1, R2, R3 in the 3 years before: A3 shares R1 and
    # R3, O2 only R1 (its R4 is after the cut); O1 itself never counts
    t = with_org_round(tables_with_coinvestor(), "O2", "R4", date(2023, 6, 1))
    ev = E.build_events(t, PIPELINE)
    eid = event_of(ev, "R4")
    assert set(Histories(ev, t, PIPELINE).org_coinvestors([eid])["org_id"]) == {"A3"}
    p1 = apply_override(PIPELINE, {"histories": {"network": {"min_shared_rounds": 1}}})
    assert set(Histories(ev, t, p1).org_coinvestors([eid])["org_id"]) == {"A3", "O2"}


def test_prior_org_counts_the_orgs_coinvestors_before_the_cut():
    from pipeline.features.candidate import prior_network, prior_org

    # A3 also in R4 (C2, at the cut or after): never counted, nor is the candidate round itself
    t = with_org_round(tables_with_coinvestor(), "A3", "R4", date(2023, 6, 1))
    ev = E.build_events(t, PIPELINE)
    eid = event_of(ev, "R4")
    h = Histories(ev, t, PIPELINE)
    rows = pl.DataFrame({"event_id": [eid] * 2, "round_id": ["R10", "R4"], "cut": [date(2023, 4, 1)] * 2})
    # C1 before the cut: R1 (O1, A3, O2), R3 (O1, A3), R9 (A3): of O1's usual co-investors, A3 (O1 itself never)
    assert prior_org(rows, t, h).tolist() == [1.0, 0.0]
    assert prior_network(rows, t, h).tolist() == [1.0, 0.0]  # A3 is also P1's usual co-investor: it counts in both
    # P1 as an angel, without an org at the cut: no co-investors of an org
    p1 = pl.col("person_id") == "P1"
    t["person_rounds"] = t["person_rounds"].with_columns(
        pl.when(p1).then(None).otherwise(pl.col(c)).alias(c) for c in ("entity_id", "org_id")
    )
    ev = E.build_events(t, PIPELINE)
    h = Histories(ev, t, PIPELINE)
    assert h.events.filter(pl.col("event_id") == eid)["org_at_t"].is_null().all()
    assert prior_org(rows, t, h).tolist() == [0.0, 0.0]


def test_org_includes_person_variant():
    p = apply_override(PIPELINE, {"histories": {"org_includes_person": True}})
    assert history(p, "org") == {"R1", "R2", "R3"}


def test_network_threshold():
    p = apply_override(PIPELINE, {"histories": {"network": {"min_shared_rounds": 3}}})
    assert history(p, "network") == set()


def test_org_from_affiliation():
    p = apply_override(PIPELINE, {"histories": {"org_at_t": "affiliation"}})
    t = tables_with_coinvestor()
    h = Histories(E.build_events(t, p), t, p)
    assert h.events.filter(pl.col("event_id") == "W1|P1|2023Q2")["org_at_t"].item() == "O1"  # P1 at O1 since 2015
    assert h.events.filter(pl.col("person_id") == "P2")["org_at_t"].is_null().all()


def test_sizes_match_frames():
    t = tables_with_coinvestor()
    ev = E.build_events(t, PIPELINE)
    h = Histories(ev, t, PIPELINE)
    sizes = h.sizes()
    for source in ("person", "org", "network", "market"):
        n = h.frame(source, ev["event_id"]).group_by("event_id").len()
        got = sizes.join(n, on="event_id", how="left").with_columns(pl.col("len").fill_null(0))
        assert (got[f"n_{source}"] == got["len"]).all(), source


def test_unknown_source():
    t = tables_with_coinvestor()
    ev = E.build_events(t, PIPELINE)
    with pytest.raises(ValueError, match="source must be"):
        Histories(ev, t, PIPELINE).frame("friends", ev["event_id"])


def test_history_years_keeps_only_the_recent_rounds():
    # R4's cut is 2023-04-01: with one year only rounds from 2022-04-01 on -> R3 for the person,
    # nothing for the org (its R2 is 2022-01-01); the market is not affected
    p = apply_override(PIPELINE, {"histories": {"history_years": 1}})
    assert history(p, "person") == {"R3"}
    assert history(p, "org") == set()
    assert history(p, "market") == history(PIPELINE, "market")


def test_max_len_keeps_the_most_recent_rounds():
    t = tables_with_coinvestor()
    ev = E.build_events(t, PIPELINE)
    full = Histories(ev, t, PIPELINE, {"years": None, "max_len": None})
    capped = Histories(ev, t, PIPELINE, {"years": None, "max_len": {"person": 1, "org": 1, "network": 1}})
    for source in ("person", "org", "network"):
        f, c = full.frame(source, ev["event_id"]), capped.frame(source, ev["event_id"])
        assert c.group_by("event_id").len()["len"].max() == 1
        latest = f.sort("date", "round_id", descending=True).group_by("event_id").first()
        assert (
            c.select("event_id", "round_id")
            .sort("event_id")
            .equals(latest.select("event_id", "round_id").sort("event_id"))
        )
    assert capped.frame("market", ev["event_id"]).equals(full.frame("market", ev["event_id"]))


def test_org_at_the_cut_is_the_last_round_not_the_chosen_one():
    # P1 chooses R4 for a new fund O2: the org at the cut stays O1, from P1's last round with an org (R3)
    t = tables_with_coinvestor()
    r4 = (pl.col("person_id") == "P1") & (pl.col("round_id") == "R4")
    t["person_rounds"] = t["person_rounds"].with_columns(
        pl.when(r4).then(pl.lit("O2")).otherwise(pl.col("entity_id")).alias("entity_id"),
        pl.when(r4).then(pl.lit("O2")).otherwise(pl.col("org_id")).alias("org_id"),
    )
    ev = E.build_events(t, PIPELINE)
    h = Histories(ev, t, PIPELINE)
    eid = event_of(ev, "R4")
    assert h.events.filter(pl.col("event_id") == eid)["org_at_t"].item() == "O1"
    assert set(h.get("org", eid)["round_id"]) == {"R2"}  # O1's rounds, never O2's
    # ties on the last date: the smallest org id
    same_day = pl.DataFrame({"person_id": ["P9", "P9"], "date": [date(2022, 2, 1)] * 2, "org_id": ["O7", "O3"]})
    from pipeline.histories import org_of_last_round

    got = org_of_last_round(pl.DataFrame({"person_id": ["P9"], "cut": [date(2022, 4, 1)]}), same_day)
    assert got.to_list() == ["O3"]
