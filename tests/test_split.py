import numpy as np
import polars as pl
import pytest

from pipeline import evaluation as V
from pipeline import events as E
from pipeline.experiments import make_model
from pipeline.models.split import SplitByAngel
from synthetic import RANDOM_PIPELINE, make_random_tables


@pytest.fixture(scope="module")
def d():
    t = make_random_tables()
    return V.build_choice_data(E.build_events(t, RANDOM_PIPELINE), t, RANDOM_PIPELINE)


def angel(data):
    """Whether each event's person has no org at the cut, in the order of ``data.events``."""
    a = data.person_features.filter(pl.col("investor_type") == "Angel (individual)")["event_id"].implode()
    return data.events["event_id"].is_in(a)


def test_make_model_split():
    m = make_model("AttentionMoE split", {}, RANDOM_PIPELINE)
    assert isinstance(m, SplitByAngel) and m.name == "AttentionMoE split"


def gated():
    """A small AttentionMoE: the model with a gate, whose weights and responsibilities the split must keep."""
    return make_model("AttentionMoE", {}, RANDOM_PIPELINE)


@pytest.fixture(scope="module")
def fitted(d):
    m = SplitByAngel(gated)
    m.fit(d[("W1", "train")], None)
    return m


def test_split_trains_one_model_per_group(fitted, d):
    a = angel(d[("W1", "train")])
    assert set(fitted.models) == {True, False}
    assert fitted.models[True].sources == ("person", "network", "market")  # angels have no org
    assert fitted.models[False].sources == ("person", "org", "network", "market")
    assert fitted.n_train == {True: a.sum(), False: (~a).sum()}


def test_split_scores_each_event_with_its_model(fitted, d):
    b = next(d[("W1", "val")].batches()).for_scoring()
    s = fitted.score(b).sort("event_id", "round_id")
    assert s.height == b.candidates.height
    for is_angel, m in fitted.models.items():
        part = b.subset(b.events.filter(angel(b) == is_angel))
        if part.events.height:
            mine = s.join(part.candidates.select("event_id", "round_id"), on=["event_id", "round_id"]).sort(
                "event_id", "round_id"
            )
            assert np.allclose(mine["score"], m.score(part).sort("event_id", "round_id")["score"])


def test_split_validate_and_weights(fitted, d):
    pos = V.validate(SplitByAngel(gated), d, "W1")
    assert set(pos["event_id"]) == set(d[("W1", "val")].events["event_id"])
    w = fitted.source_weights(d[("W1", "val")])
    assert w.height == d[("W1", "val")].events.height
    assert (w.select(pl.sum_horizontal("w_person", "w_org", "w_network")).to_series() - 1).abs().max() < 1e-5
    r = fitted.responsibilities(d[("W1", "val")])
    assert r.height == d[("W1", "val")].events["choices"].list.len().sum()  # one row per chosen round
