import polars as pl
import pytest

from pipeline import evaluation as V
from pipeline import events as E
from pipeline.features.event import EVENT_CATEGORICAL, event_features
from pipeline.models.baselines import NaiveBayes, RandomRanker, source_scores
from pipeline.models.lgbm import LambdaRank
from synthetic import RANDOM_PIPELINE, make_random_tables


@pytest.fixture(scope="module")
def d():
    t = make_random_tables()
    return V.build_choice_data(E.build_events(t, RANDOM_PIPELINE), t, RANDOM_PIPELINE)


def small(**kw):
    return LambdaRank(n_estimators=20, min_data_in_leaf=1, **kw)


def mrr(pos):
    return (1 / pos["position"]).mean()


def test_source_scores_match_naive_bayes(d):
    b = next(d[("W1", "val")].batches())
    s = source_scores(b, ("person", "org", "network", "market"))
    for src in ("person", "org", "network", "market"):
        nb = NaiveBayes((src,)).score(b).sort("event_id", "round_id")
        assert (nb["score"] - s.sort("event_id", "round_id")[f"score_{src}"]).abs().max() < 1e-9


def test_event_features_one_row_per_event(d):
    b = next(d[("W1", "val")].batches())
    f = event_features(b)
    assert f.height == b.events.height and set(EVENT_CATEGORICAL) <= set(f.columns)
    assert f.filter(pl.col("investor_type") == "Angel (individual)")["n_org"].max() == 0


def test_lgbm_validate_scores_every_event(d):
    pos = V.validate(small(), d, "W1")
    assert set(pos["event_id"]) == set(d[("W1", "val")].events["event_id"]) and pos["position"].min() >= 1


def test_lgbm_ablation_drops_columns(d):
    m = small()
    m.fit(d[("W1", "train")], None, ("person", "market"))
    assert m.feature_names and not [c for c in m.feature_names if "_org" in c or "_network" in c]
    assert set(m.importance_by_source()) <= {"person", "market", "event"}


def test_lgbm_beats_random(d):
    assert mrr(V.validate(small(), d, "W1")) > mrr(V.validate(RandomRanker(), d, "W1"))


def test_lgbm_unseen_category(d):
    m = small()
    m.fit(d[("W1", "train")], None)
    b = next(d[("W1", "val")].batches())
    b.person_features = b.person_features.with_columns(pl.lit("Never seen").alias("investor_type"))
    assert m.score(b.for_scoring()).height == b.candidates.height


def test_lgbm_refit_resets(d):
    m = small()
    m.fit(d[("W1", "train")], None, ("person", "market"))
    m.fit(d[("W1", "train")], None)
    assert any("_org" in c for c in m.feature_names) and m.booster.num_trees() == 20


def test_lgbm_needs_training_events(d):
    empty = d[("W1", "train")].subset(d[("W1", "train")].events.head(0))
    with pytest.raises(ValueError, match="no training events"):
        small().fit(empty, None)


def test_lgbm_without_market(d):
    m = small()
    m.fit(d[("W1", "train")], None, ("person", "org"))
    assert not [c for c in m.feature_names if c.startswith("match_market_")]


def test_lgbm_frame_is_float32(d):
    m = small()
    b = next(d[("W1", "val")].batches())
    f = m._frame(b)
    numeric = [c for c in f.columns if c not in ("event_id", "round_id", *EVENT_CATEGORICAL)]
    assert numeric and all(f.schema[c] == pl.Float32 for c in numeric)


def test_frequency_encoding(d):
    from pipeline.features.event import category_frequencies, frequency_encoded

    ev = pl.DataFrame({"investor_type": ["VC", "VC", "Angel", None], "role_group": [None, "partner", None, None]})
    f = category_frequencies(ev)
    assert f["investor_type"] == {"VC": 0.5, "Angel": 0.25, "null": 0.25}
    new = pl.DataFrame({"investor_type": ["Angel", "Corporate", None], "role_group": ["partner", "x", None]})
    assert new.select(frequency_encoded("investor_type", f))["investor_type"].to_list() == [0.25, 0.0, 0.25]
    m = small(encoding="frequency")
    m.fit(d[("W1", "train")], None)
    assert m.score(d[("W1", "val")].for_scoring()).height == d[("W1", "val")].candidates.height
