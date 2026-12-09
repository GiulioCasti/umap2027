import numpy as np
import polars as pl
import pytest

from pipeline import evaluation as V
from pipeline import events as E
from pipeline.features.event import event_features
from pipeline.features.match import attributes
from pipeline.models.base import SourceWeighted
from pipeline.models.moe import MoE
from synthetic import RANDOM_PIPELINE, make_random_tables

W = ["w_person", "w_org", "w_network", "w_market"]


@pytest.fixture(scope="module")
def d():
    t = make_random_tables()
    return V.build_choice_data(E.build_events(t, RANDOM_PIPELINE), t, RANDOM_PIPELINE)


@pytest.fixture(scope="module")
def fitted(d):
    m = MoE()
    m.fit(d[("W1", "train")], None)
    return m


def test_moe_is_source_weighted(fitted):
    assert isinstance(fitted, SourceWeighted)


def test_moe_weights_sum_to_one_and_mask(d, fitted):
    val = d[("W1", "val")]
    w = fitted.source_weights(val).join(event_features(val), on="event_id")
    assert w.height == val.events.height
    assert (w.select(pl.sum_horizontal(W)).to_series() - 1).abs().max() < 1e-9
    assert w.filter(pl.col("n_org") == 0)["w_org"].max() == 0
    assert w.filter(pl.col("n_network") == 0)["w_network"].max() in (0, None)
    assert w.filter(pl.col("investor_type") == "Angel (individual)")["w_org"].max() == 0


def test_moe_validate_scores_every_event(d):
    pos = V.validate(MoE(), d, "W1")
    assert set(pos["event_id"]) == set(d[("W1", "val")].events["event_id"]) and pos["position"].min() >= 1


def test_moe_prefers_informative_source(d, fitted):
    w = fitted.source_weights(d[("W1", "test")])
    assert w["w_person"].mean() > w["w_org"].mean()


def test_moe_beta_on_grid(fitted):
    assert set(fitted.beta) == {"person", "org", "network", "market"}
    assert all(any(np.isclose(b, fitted.betas)) for b in fitted.beta.values())
    assert fitted.beta["person"] > fitted.betas.min()


def test_moe_responsibilities_sum_to_one(d, fitted):
    val = d[("W1", "val")]
    r = fitted.responsibilities(val).join(event_features(val), on="event_id")
    cols = ["r_person", "r_org", "r_network", "r_market"]
    assert r.height == val.events["choices"].list.len().sum()  # one row per chosen round
    assert (r.select(pl.sum_horizontal(cols)).to_series() - 1).abs().max() < 1e-9
    assert r.filter(pl.col("n_org") == 0)["r_org"].max() == 0


def test_moe_single_source(d):
    m = MoE()
    m.fit(d[("W1", "train")], None, ("person",))
    w = m.source_weights(d[("W1", "val")])
    assert (w["w_person"] == 1).all() and (w.select("w_org", "w_network", "w_market").to_numpy() == 0).all()


def test_moe_unseen_category(d, fitted):
    b = next(d[("W1", "val")].batches())
    b.person_features = b.person_features.with_columns(pl.lit("Never seen").alias("investor_type"))
    assert fitted.score(b.for_scoring()).height == b.candidates.height


def test_moe_refit_resets(d):
    m = MoE()
    m.fit(d[("W1", "train")], None, ("person", "market"))
    m.fit(d[("W1", "train")], None)
    assert set(m.beta) == {"person", "org", "network", "market"} and m.sources == ("person", "org", "network", "market")


def test_moe_score_ignores_labels(d, fitted):
    b = next(d[("W1", "val")].batches())
    view = b.for_scoring()
    a = fitted.score(view).sort("event_id", "round_id")
    shuffled = view.subset(view.events, view.candidates.sample(fraction=1.0, shuffle=True, seed=1))
    assert np.allclose(a["score"], fitted.score(shuffled).sort("event_id", "round_id")["score"])


def test_moe_needs_training_events(d):
    empty = d[("W1", "train")].subset(d[("W1", "train")].events.head(0))
    with pytest.raises(ValueError, match="no training events"):
        MoE().fit(empty, None)


@pytest.mark.parametrize("active", [("org",), ("org", "network")])
def test_moe_event_without_available_source(d, active):
    m = MoE()
    m.fit(d[("W1", "train")], None, active)  # angels have no org: with ("org",) no source is left
    val = d[("W1", "val")]
    w = m.source_weights(val)
    assert (
        not np.isnan(w.select(W).to_numpy()).any()
        and (w.select(pl.sum_horizontal(W)).to_series() - 1).abs().max() < 1e-9
    )
    assert np.isfinite(V.evaluate(m, val)["position"].to_numpy()).all()


def test_betas_ignore_masked_events():
    from pipeline.models.moe import fit_betas

    betas = np.array([0.5, 1.0, 2.0])
    # one source, two events; log-likelihood beta*C - L: event 0 -> [-9.5, 0, 2], event 1 -> [0.5, -4, -7]
    C = np.array([[1.0], [1.0]])
    L = np.array([[[10.0, 1.0, 0.0]], [[0.0, 5.0, 9.0]]])  # ll = beta*C - L
    assert fit_betas(C, L, np.array([[True], [True]]), betas) == [1]  # summed: [-9, -4, -5] -> beta 1
    assert fit_betas(C, L, np.array([[True], [False]]), betas) == [2]  # event 1 masked: only event 0 counts -> beta 2


def test_moe_theta_nonnegative(fitted):
    assert all((np.asarray(t) >= 0).all() for t in fitted.theta.values())


def test_moe_attribute_weights(fitted):
    a = fitted.attribute_weights()
    assert set(a.columns) == {"source", "column", "theta"}
    per_source = a.group_by("source").len()
    k = len(attributes(RANDOM_PIPELINE))
    d = len(RANDOM_PIPELINE["features"]["match"]["decays"])
    assert dict(per_source.iter_rows()) == {
        "person": d * k,
        "org": d * k,
        "network": d * k,
        "market": k,
    }  # market: no decay


def test_moe_large_penalty_stays_at_start(d):
    m = MoE(l2_theta=1e9)
    m.fit(d[("W1", "train")], None)
    for s, t in m.theta.items():
        assert np.allclose(t, m.theta_start[s], atol=1e-4)


def test_moe_improves_on_start(fitted):
    assert fitted.loglik >= fitted.loglik_start - 1e-6


def test_moe_gradient(d):
    from scipy.optimize import check_grad

    m = MoE(keep_objective=True)  # keeps the training arrays: tests only
    m.fit(d[("W1", "train")], None)
    f, x0 = m._objective, m._x
    x = x0 + np.random.default_rng(0).uniform(0, 0.1, len(x0))
    err = check_grad(lambda z: f(z)[0], lambda z: f(z)[1], x)
    assert err / np.linalg.norm(f(x)[1]) < 1e-4


def test_moe_frequency_encoding(d):
    m = MoE(encoding="frequency")
    m.fit(d[("W1", "train")], None)
    assert m.gate_inputs.categories == {}  # no one-hot columns
    assert abs(sum(m.gate_inputs.frequencies["investor_type"].values()) - 1) < 1e-9
    b = next(d[("W1", "val")].batches())
    b.person_features = b.person_features.with_columns(pl.lit("Never seen").alias("investor_type"))
    assert m.score(b.for_scoring()).height == b.candidates.height  # unseen -> share 0
