import math

import polars as pl
import pytest
from scipy.stats import ttest_1samp

from pipeline import evaluation as V
from pipeline import events as E
from pipeline.config import apply_override
from pipeline.models.base import Ranker
from pipeline.models.baselines import RandomRanker
from synthetic import RANDOM_PIPELINE
from test_candidates import PIPELINE as CANDIDATES_PIPELINE
from test_candidates import tables_q2_2023
from test_match import PIPELINE as MATCH_PIPELINE

PIPELINE = apply_override(
    MATCH_PIPELINE,
    {
        "candidates": CANDIDATES_PIPELINE["candidates"],
        "seeds": CANDIDATES_PIPELINE["seeds"],
        "person_features": {"role_groups": {"partner": ["Partner"]}},
        "evaluation": {"bootstrap": 200},
        "sources": ["person", "org", "network", "market"],
    },
)


class LatestFirst:
    """A whole new model in one file: prefers the latest round. Records what it was fitted on."""

    name = "latest first"

    def __init__(self):
        self.calls: list[tuple] = []

    def fit(self, train, val, active_sources=("person",)):
        self.calls.append((set(train.events["event_id"]), None if val is None else set(val.events["event_id"])))

    def score(self, data):
        dates = data.tables["rounds"].select("round_id", pl.col("date").cast(pl.Int64).cast(pl.Float64).alias("score"))
        return data.candidates.join(dates, on="round_id").select("event_id", "round_id", "score")


def data(pipeline=PIPELINE):
    t = tables_q2_2023()
    return V.build_choice_data(E.build_events(t, pipeline), t, pipeline)


def test_positions_count_half_the_ties():
    cands = pl.DataFrame({"event_id": ["e"] * 4, "round_id": list("abcd"), "is_chosen": [False, True, False, False]})
    scores = cands.select("event_id", "round_id").with_columns(pl.Series("score", [3.0, 2.0, 2.0, 1.0]))
    pos = V.positions(scores, cands)
    assert pos["position"].item() == 2.5 and pos["n_candidates"].item() == 4  # 1 + one higher + half of one tie
    assert pos["neg_above"].item() == 1.5 and pos["n_negatives"].item() == 3
    with pytest.raises(ValueError, match="exactly one"):
        V.positions(scores.head(3), cands)
    with pytest.raises(ValueError, match="NaN"):
        V.positions(scores.with_columns(pl.lit(float("nan")).alias("score")), cands)


def test_positions_with_several_chosen_rounds():
    # a and c chosen: c is above a, so a's position counts it; read alone, a is second
    cands = pl.DataFrame({"event_id": ["e"] * 4, "round_id": list("abcd"), "is_chosen": [True, False, True, False]})
    scores = cands.select("event_id", "round_id").with_columns(pl.Series("score", [2.0, 3.0, 4.0, 1.0]))
    pos = V.positions(scores, cands)
    assert dict(pos.select("round_id", "position").iter_rows()) == {"a": 3.0, "c": 1.0}
    assert V.ranks(pos.filter(pl.col("round_id") == "a"))["position"].item() == 2.0


def test_fake_model_runs_through_the_protocol():
    m = LatestFirst()
    assert isinstance(m, Ranker)
    pos = V.run(m, data(apply_override(PIPELINE, {"events": {"validation_months": [3]}})), "W1")
    # W1: R1 (2021-03-10) is the only event of 2021 and falls in val: one fit, on train + val
    assert m.calls == [({"W1|P1|2021Q1"}, None)]
    # W1 test event P1 in 2023Q2, chose R4 (06-01) and R8 (06-15): R7 (06-20) is later than both, R8 than R4
    got = dict(pos.filter(pl.col("event_id") == "W1|P1|2023Q2").select("round_id", "position").iter_rows())
    assert got == {"R4": 3.0, "R8": 2.0}


def test_random_scores_every_candidate():
    d = data()
    model = RandomRanker()
    model.fit(d[("W1", "train")], d[("W1", "val")], ("person", "org", "market"))
    test = d[("W1", "test")]
    pos = V.evaluate(model, test)
    assert pos.height == test.events["choices"].list.len().sum() and pos["position"].min() >= 1


def one_chosen(event_ids, persons, positions, n_candidates=500):
    """Rows of :func:`V.positions` with one chosen round per event at ``positions``."""
    return pl.DataFrame(
        {
            "event_id": event_ids,
            "person_id": persons,
            "round_id": ["r"] * len(event_ids),
            "score": [0.0] * len(event_ids),
            "neg_above": [p - 1 for p in positions],
            "n_negatives": [n_candidates - 1] * len(event_ids),
        }
    )


def test_metrics_and_compare():
    pos = one_chosen(["a", "b", "c"], ["p", "p", "q"], [1.0, 20.0, 200.0])
    m = {r["metric"]: r["mean"] for r in V.metrics(pos, PIPELINE).iter_rows(named=True)}
    assert m["HR@10"] == pytest.approx(1 / 3) and m["MRR"] == pytest.approx((1 + 1 / 20 + 1 / 200) / 3)
    assert (
        m["HR@1"] == pytest.approx(1 / 3) and m["HR@20"] == pytest.approx(2 / 3) and m["HR@100"] == pytest.approx(2 / 3)
    )
    assert m["NDCG@10"] == pytest.approx(1 / 3)  # only the first is in the top 10: 1 / log2(2) = 1
    assert m["NDCG@5"] == pytest.approx(1 / 3)
    assert m["NDCG@20"] == pytest.approx((1 + 1 / math.log2(21)) / 3) and m["NDCG@100"] == m["NDCG@20"]
    assert m["AUC"] == pytest.approx((1 + (1 - 19 / 499) + (1 - 199 / 499)) / 3)
    assert m["HR@1%"] == pytest.approx(1 / 3) and m["Recall@1%"] == pytest.approx(1 / 3)  # top 5 of 500
    d = V.compare(pos, pos.with_columns(pl.lit(0.0).alias("neg_above")), PIPELINE)
    assert d.filter(pl.col("metric") == "HR@10")["diff"].item() == pytest.approx(-2 / 3)
    assert d.filter(pl.col("metric") == "AUC")["diff"].item() == pytest.approx(-(19 / 499 + 199 / 499) / 3)
    with pytest.raises(ValueError, match="same events"):
        V.compare(pos, pos.head(2), PIPELINE)


def test_paired_t_test():
    d = pl.Series([0.1, 0.3, -0.2, 0.4, 0.5, 0.0])
    alone = pl.Series(list("abcdef"))  # one event per person: the ordinary paired t-test
    assert V.paired_t_test(alone, d) == pytest.approx(ttest_1samp(d.to_numpy(), 0).pvalue)
    # every event three times under the same person: no new evidence, the same p-value up to the order of the rows
    assert V.paired_t_test(pl.concat([alone] * 3), pl.concat([d] * 3)) == pytest.approx(V.paired_t_test(alone, d))
    assert V.paired_t_test(alone, d * 0) == 1.0
    assert V.paired_t_test(pl.Series(["a", "a"]), pl.Series([0.1, 0.2])) == 1.0  # one person: nothing to test
    pos = one_chosen(list("abcdefg"), list("ppqrstu"), [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    c = V.compare(pos, pos.with_columns(pl.lit(30.0).alias("neg_above")), PIPELINE)
    assert 0 <= c.filter(pl.col("metric") == "NDCG@10")["p_value"].item() < 0.001


def test_holm():
    d = pl.DataFrame({"f": ["x"] * 4 + ["y"], "p_value": [0.03, 0.01, 0.04, 0.01, 0.04]})
    # x: 0.01 × 4 (twice, the tie), then 0.03 × 2 = 0.06, and 0.04 × 1 not below it; y: alone, unchanged
    assert V.holm(d, ["f"])["p_holm"].to_list() == pytest.approx([0.06, 0.04, 0.06, 0.04, 0.04])
    assert V.holm(d.with_columns(pl.lit(0.9).alias("p_value")), ["f"])["p_holm"].to_list() == [1.0] * 4 + [0.9]


def test_metrics_and_compare_average_the_seeds():
    # event a at position 1 with seed 0 and 3 with seed 1, event b at 10 with both
    s0 = one_chosen(["a", "b"], ["p", "q"], [1.0, 10.0]).with_columns(pl.lit(0).alias("seed"))
    s1 = one_chosen(["a", "b"], ["p", "q"], [3.0, 10.0]).with_columns(pl.lit(1).alias("seed"))
    pos = pl.concat([s0, s1])
    m = {r["metric"]: r["mean"] for r in V.metrics(pos, PIPELINE).iter_rows(named=True)}
    assert m["MRR"] == pytest.approx(((1 + 1 / 3) / 2 + 1 / 10) / 2) and m["HR@1"] == pytest.approx(1 / 4)
    assert V.metrics(s0, PIPELINE).equals(V.metrics(s0.drop("seed"), PIPELINE))  # one seed = no seed column
    d = V.compare(pos, s0.drop("seed"), PIPELINE)  # the first averaged over its two seeds, the second has one
    assert d.filter(pl.col("metric") == "MRR")["diff"].item() == pytest.approx(((1 + 1 / 3) / 2 - 1) / 2)
    groups = pl.DataFrame({"event_id": ["a", "b"], "round_id": ["r", "r"], "kind": ["x", "y"]})
    by = V.metrics_by_group(pos, groups, "kind", PIPELINE).filter(pl.col("metric") == "MRR")
    assert by["events"].to_list() == [1, 1] and by["mean"].to_list() == pytest.approx([(1 + 1 / 3) / 2, 1 / 10])
    d = V.compare_by_group(pos, s0.drop("seed"), groups, "kind", PIPELINE).filter(pl.col("metric") == "MRR")
    assert d["diff"].to_list() == pytest.approx([(1 + 1 / 3) / 2 - 1, 0.0])


def test_metrics_with_several_chosen_rounds():
    # one event, two chosen rounds: x first (no negative above), y after x and three negatives (position 5)
    pos = pl.DataFrame(
        {
            "event_id": ["e", "e"],
            "person_id": ["p", "p"],
            "round_id": ["x", "y"],
            "score": [5.0, 2.0],
            "neg_above": [0.0, 3.0],
            "n_negatives": [498, 498],
        }
    )
    m = {r["metric"]: r["mean"] for r in V.metrics(pos, PIPELINE).iter_rows(named=True)}
    assert m["MRR"] == 1.0 and m["HR@1"] == 1.0
    assert m["NDCG@10"] == pytest.approx((1 + 1 / math.log2(6)) / (1 + 1 / math.log2(3)))
    assert m["NDCG@5"] == pytest.approx(m["NDCG@10"])  # y, at position 5, is in the top 5 too
    assert m["AUC"] == pytest.approx(1 - 3 / 498 / 2)
    assert m["Recall@1%"] == 1.0  # both in the top 5 of 500


def test_metrics_by_group_split_the_same_positions():
    pos = one_chosen(list("abcd"), list("ppqr"), [1.0, 3.0, 10.0, 40.0])
    groups = pl.DataFrame({"event_id": list("abcd"), "round_id": ["r"] * 4, "kind": ["x", "x", "y", "y"]})
    by = V.metrics_by_group(pos, groups, "kind", PIPELINE).filter(pl.col("metric") == "MRR")
    assert by["kind"].to_list() == ["x", "y"] and by["events"].to_list() == [2, 2] and by["people"].to_list() == [1, 2]
    assert by["mean"].to_list() == pytest.approx([(1 + 1 / 3) / 2, (1 / 10 + 1 / 40) / 2])
    d = V.compare_by_group(pos, pos.with_columns(pl.lit(0.0).alias("neg_above")), groups, "kind", PIPELINE)
    assert d.filter(pl.col("metric") == "MRR")["diff"].to_list() == pytest.approx(
        [(1 / 3 - 1) / 2, (1 / 10 + 1 / 40 - 2) / 2]
    )


def test_group_of_chosen_rounds_reads_them_alone():
    # the event's other chosen round is neither positive nor negative within a group of chosen rounds
    pos = pl.DataFrame(
        {
            "event_id": ["e", "e"],
            "person_id": ["p", "p"],
            "round_id": ["x", "y"],
            "score": [5.0, 2.0],
            "neg_above": [0.0, 3.0],
            "n_negatives": [498, 498],
        }
    )
    groups = pl.DataFrame({"event_id": ["e", "e"], "round_id": ["x", "y"], "kind": ["old", "new"]})
    by = V.metrics_by_group(pos, groups, "kind", PIPELINE).filter(pl.col("metric") == "MRR")
    assert dict(by.select("kind", "mean").iter_rows()) == {"new": pytest.approx(1 / 4), "old": 1.0}


def test_groups_of_the_chosen_rounds():
    d = data()[("W1", "test")]
    g = V.groups(d.events, d.tables, d.pipeline)
    assert g.height == d.events["choices"].list.len().sum()
    k = g.group_by("event_id").agg(pl.len(), pl.col("n_choices").first())
    assert (k.filter(pl.col("len") == 1)["n_choices"] == "1").all() and (
        k.filter(pl.col("len") >= 3)["n_choices"] == "3+"
    ).all()
    assert set(g.columns) == {
        "event_id",
        "round_id",
        "investor_type",
        "angel_at_cut",
        "history_band",
        "role_group",
        "n_choices",
        "is_angel",
        "round_stage",
        "is_lead",
        "syndicate",
    }
    assert (g["angel_at_cut"] == (g["investor_type"] == "Angel (individual)")).all()
    assert g["role_group"].null_count() == 0 and (g["angel_at_cut"] == (g["role_group"] == V.NO_FUND)).all()
    assert (
        g["history_band"].null_count() == 0 and g["round_stage"].null_count() == 0 and g["syndicate"].null_count() == 0
    )
    stage = E.chosen(d.events).join(d.tables["rounds"].select("round_id", "stage"), on="round_id")
    stage = stage.select("event_id", "round_id", "stage")
    j = g.join(stage, on=["event_id", "round_id"])
    assert j.height == g.height and j.select((pl.col("round_stage").cast(pl.String) == pl.col("stage")).all()).item()


def test_validate_scores_the_validation_events():
    d = data(apply_override(PIPELINE, {"events": {"validation_months": list(range(1, 13))}}))  # W2 val = all of 2023
    assert d[("W2", "val")].events.height > 0
    pos = V.validate(RandomRanker(), d, "W2")
    assert set(pos["event_id"]) == set(d[("W2", "val")].events["event_id"])


def test_bootstrap_mean():
    persons = pl.Series(["p", "p", "q", "r"])
    mean, se = V.bootstrap_mean(pl.Series([1.0, 1.0, 1.0, 1.0]), persons, PIPELINE)
    assert (mean, se) == (1.0, 0.0)
    mean, se = V.bootstrap_mean(pl.Series([0.0, 0.0, 1.0, 1.0]), persons, PIPELINE)
    assert mean == 0.5 and se > 0


def test_group_difference():
    x, f = pl.Series([1.0, 2.0, 3.0, 0.0, 1.0, 2.0]), pl.Series([True] * 3 + [False] * 3)
    d = V.group_difference(x, pl.Series(list("abcdef")), f, RANDOM_PIPELINE)
    assert d["diff"] == 1.0 and d["ci_low"] < 1.0 < d["ci_high"] and 0.2 < d["p_value"] < 0.4
    # each person has one event in both groups, always 1 apart: clustering sees that the difference is certain
    same = V.group_difference(x, pl.Series(list("abcabc")), f, RANDOM_PIPELINE)
    assert [same["ci_low"], same["ci_high"]] == pytest.approx([1.0, 1.0]) and same["p_value"] < 1e-6
