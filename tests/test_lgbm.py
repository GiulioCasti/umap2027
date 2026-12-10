import polars as pl
import pytest

from pipeline import evaluation as V
from pipeline import events as E
from pipeline.features.event import EVENT_CATEGORICAL, event_features
from pipeline.models.baselines import RandomRanker
from pipeline.models.lgbm import CATEGORICAL, LambdaRank
from synthetic import RANDOM_PIPELINE, make_random_tables


@pytest.fixture(scope="module")
def d():
    t = make_random_tables()
    return V.build_choice_data(E.build_events(t, RANDOM_PIPELINE), t, RANDOM_PIPELINE)


def small(**kw):
    return LambdaRank(n_estimators=20, min_data_in_leaf=1, **kw)


def mrr(pos):
    return (1 / pos["position"]).mean()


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
    assert set(m.importance_by_source()) <= {"person", "market", "candidate", "event"}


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
    numeric = [c for c in f.columns if c not in ("event_id", "round_id", *CATEGORICAL)]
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


def test_lgbm_sees_the_candidate_as_the_transformers_do(d):
    """The candidate's own columns and the access counts: the values of pipeline.features.candidate, the same the
    transformers read as cells; no prior_network without the network, no prior_org without the org."""
    from pipeline.features.candidate import prior_network, prior_org, round_cells

    m = small()
    m.fit(d[("W1", "train")], None)
    b = next(d[("W1", "val")].batches()).for_scoring()
    f = m._frame(b)
    cells = round_cells(b.tables, b.pipeline)
    j = f.select("round_id", "cand_amount", "cand_stage_rank", "cand_country").join(cells, on="round_id")
    assert j.height == f.height
    assert j.select((pl.col("cand_amount").eq_missing(pl.col("amount").cast(pl.Float32))).all()).item()
    assert j.select((pl.col("cand_stage_rank").eq_missing(pl.col("stage_rank").cast(pl.Float32))).all()).item()
    assert (j["cand_country"] == j["country"]).all()
    c = b.candidates.select("event_id", "round_id").join(b.events.select("event_id", "cut"), on="event_id")
    want = c.with_columns(
        pl.Series("p", prior_network(c, b.tables, b.histories)), pl.Series("o", prior_org(c, b.tables, b.histories))
    )
    got = f.select("event_id", "round_id", "prior_network", "prior_org").join(want, on=["event_id", "round_id"])
    assert (got["prior_network"] == got["p"]).all() and (got["prior_org"] == got["o"]).all()
    assert got["prior_org"].max() > 0
    assert {f"cand_{x}" for x in ("sector", "stage", "country", "path")} <= set(m.feature_names)
    assert {"prior_network", "prior_org"} <= set(m.feature_names)
    no_net = small()
    no_net.fit(d[("W1", "train")], None, ("person", "org", "market"))
    assert "prior_network" not in no_net._frame(b).columns and "prior_network" not in no_net.feature_names
    assert "prior_org" in no_net.feature_names
    no_org = small()
    no_org.fit(d[("W1", "train")], None, ("person", "network", "market"))
    assert "prior_org" not in no_org._frame(b).columns and "prior_org" not in no_org.feature_names
    assert "prior_network" in no_org.feature_names
    assert set(no_org.importance_by_source()) <= {"person", "network", "market", "candidate", "event"}
