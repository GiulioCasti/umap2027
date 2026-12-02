import polars as pl
import pytest

from pipeline import evaluation as V
from pipeline import events as E
from pipeline.config import apply_override
from pipeline.models.base import Ranker
from pipeline.models.baselines import RandomRanker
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
    with pytest.raises(ValueError, match="exactly one"):
        V.positions(scores.head(3), cands)


def test_fake_model_runs_through_the_protocol():
    m = LatestFirst()
    assert isinstance(m, Ranker)
    pos = V.run(m, data(apply_override(PIPELINE, {"events": {"validation_months": [3]}})), "W1")
    # W1: R1 (2021-03-10) is the only event of 2021 and falls in val -> fit(train = {}, val = {R1}),
    # then the refit on train + val
    assert m.calls == [(set(), {"W1|P1|R1"}), ({"W1|P1|R1"}, None)]
    # W1 test event P1-R4 (2023-06-01): candidates R4, R6 (04-20), R7 (06-20) -> R7 is later
    assert pos.filter(pl.col("event_id") == "W1|P1|R4")["position"].item() == 2.0


def test_random_scores_every_candidate():
    d = data()
    model = RandomRanker()
    model.fit(d[("W1", "train")], d[("W1", "val")], ("person", "org", "market"))
    pos = V.evaluate(model, d[("W1", "test")])
    assert pos.height == d[("W1", "test")].events.height and pos["position"].min() >= 1


def test_metrics_and_compare():
    pos = pl.DataFrame(
        {"event_id": ["a", "b", "c"], "person_id": ["p", "p", "q"], "position": [1.0, 20.0, 200.0], "n_candidates": 500}
    )
    m = {r["metric"]: r["mean"] for r in V.metrics(pos, PIPELINE).iter_rows(named=True)}
    assert m["HR@10"] == pytest.approx(1 / 3) and m["MRR"] == pytest.approx((1 + 1 / 20 + 1 / 200) / 3)
    assert (
        m["HR@1"] == pytest.approx(1 / 3) and m["HR@20"] == pytest.approx(2 / 3) and m["HR@100"] == pytest.approx(2 / 3)
    )
    assert m["NDCG@10"] == pytest.approx(1 / 3)  # only the first is in the top 10: 1 / log2(2) = 1
    assert m["AUC"] == pytest.approx((1 + (1 - 19 / 499) + (1 - 199 / 499)) / 3)
    d = V.compare(pos, pos.with_columns(pl.lit(1.0).alias("position")), PIPELINE)
    assert d.filter(pl.col("metric") == "HR@10")["diff"].item() == pytest.approx(-2 / 3)
    assert d.filter(pl.col("metric") == "AUC")["diff"].item() == pytest.approx(-(19 / 499 + 199 / 499) / 3)
    with pytest.raises(ValueError, match="same events"):
        V.compare(pos, pos.head(2), PIPELINE)


def test_metrics_by_group_split_the_same_positions():
    pos = pl.DataFrame(
        {"event_id": list("abcd"), "person_id": list("ppqr"), "position": [1.0, 3.0, 10.0, 40.0], "n_candidates": 500}
    )
    groups = pl.DataFrame({"event_id": list("abcd"), "kind": ["x", "x", "y", "y"]})
    by = V.metrics_by_group(pos, groups, "kind", PIPELINE).filter(pl.col("metric") == "MRR")
    assert by["kind"].to_list() == ["x", "y"] and by["events"].to_list() == [2, 2] and by["people"].to_list() == [1, 2]
    assert by["mean"].to_list() == pytest.approx([(1 + 1 / 3) / 2, (1 / 10 + 1 / 40) / 2])
    d = V.compare_by_group(pos, pos.with_columns(pl.lit(1.0).alias("position")), groups, "kind", PIPELINE)
    assert d.filter(pl.col("metric") == "MRR")["diff"].to_list() == pytest.approx(
        [(1 / 3 - 1) / 2, (1 / 10 + 1 / 40 - 2) / 2]
    )


def test_groups_of_the_events():
    d = data()[("W1", "test")]
    g = V.groups(d.events, d.tables)
    assert g.height == d.events.height
    assert set(g.columns) == {
        "event_id",
        "investor_type",
        "history_band",
        "is_angel",
        "round_stage",
        "is_lead",
        "syndicate",
    }
    assert (
        g["history_band"].null_count() == 0 and g["round_stage"].null_count() == 0 and g["syndicate"].null_count() == 0
    )
    chosen = d.events.join(d.tables["rounds"].select("round_id", "stage"), on="round_id").select("event_id", "stage")
    assert g.join(chosen, on="event_id").select((pl.col("round_stage").cast(pl.String) == pl.col("stage")).all()).item()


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
