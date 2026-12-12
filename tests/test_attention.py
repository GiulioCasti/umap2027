import numpy as np
import polars as pl
import pytest

from pipeline import evaluation as V
from pipeline import events as E
from pipeline.experiments import make_model
from pipeline.models.tokens import (
    MISSING,
    PAD,
    PERSON_CATEGORICAL,
    PERSON_NUMERIC,
    ROUND_NUMERIC,
    TOKEN_SOURCES,
    UNSEEN,
    ple,
)
from synthetic import RANDOM_PIPELINE, make_random_tables


@pytest.fixture(scope="module")
def t():
    return make_random_tables()


@pytest.fixture(scope="module")
def d(t):
    return V.build_choice_data(E.build_events(t, RANDOM_PIPELINE), t, RANDOM_PIPELINE)


def small():
    return make_model("Attention", {}, RANDOM_PIPELINE)


def test_validate_scores_every_event(d):
    pos = V.validate(small(), d, "W1")
    assert set(pos["event_id"]) == set(d[("W1", "val")].events["event_id"]) and pos["position"].min() >= 1


def test_ablation_drops_tokens(d):
    m = small()
    m.fit(d[("W1", "train")], None, ("person", "market"))
    b = next(d[("W1", "val")].batches())
    x = m.tok.encode(b.for_scoring(), m.active, with_label=False)
    assert x["H_mask"].shape[1] == m.tok.max_len["person"]
    assert set(np.unique(x["H_src"][x["H_mask"]])) <= {TOKEN_SOURCES.index("person")}
    assert m.score(b.for_scoring()).height == b.candidates.height
    off = {c for c, on in zip(PERSON_NUMERIC, x["U_num_on"][0], strict=True) if not on}
    assert off == {"n_org", "n_network", "org_size", "org_median_round_amount"}  # off, not 0
    assert x["U_num_on"].all(0).sum() == len(PERSON_NUMERIC) - len(off)


def test_without_market_zeroes_its_columns(d):
    m = small()
    m.fit(d[("W1", "train")], None, ("person", "org", "network"))
    x = m.tok.encode(next(d[("W1", "val")].batches()).for_scoring(), m.active, with_label=False)
    assert not x["C_mkt"].any()


def test_history_years_limits_tokens(t):
    from pipeline.config import apply_override

    p = apply_override(RANDOM_PIPELINE, {"features": {"history": {"years": 1}}})
    d = V.build_choice_data(E.build_events(t, p), t, p)
    m = make_model("Attention", {}, p)
    m.fit(d[("W1", "train")], None)
    b = next(d[("W1", "val")].batches())
    x = m.tok.encode(b.for_scoring(), m.active, with_label=False)
    years = x["H_num"][..., ROUND_NUMERIC.index("years_before")][x["H_mask"]]
    assert years.max() <= 1.01


def test_refit_resets_and_unseen_category(d):
    m = small()
    m.fit(d[("W1", "train")], None, ("person", "market"))
    m.fit(d[("W1", "train")], None)
    assert m.active == ("person", "org", "network", "market")
    b = next(d[("W1", "val")].batches())
    b.person_features = b.person_features.with_columns(pl.lit("Never seen").alias("investor_type"))
    assert m.score(b.for_scoring())["score"].is_finite().all()


def test_missing_unseen_and_angel_role_codes(d):
    """A null category is MISSING, a value never seen in training UNSEEN; an angel's role (no org) is no cell."""
    m = small()
    m.fit(d[("W1", "train")], None)
    seen = next(iter(m.tok.vocab["country"]))
    codes = m.tok._cat(pl.DataFrame({"country": [seen, None, "Never seen"]}), ["country"])[:, 0]
    assert codes.tolist() == [m.tok.vocab["country"][seen], MISSING, UNSEEN]
    b = next(d[("W1", "val")].batches()).for_scoring()
    x = m.tok.encode(b, m.active, with_label=False)
    roles = x["U_cat"][:, PERSON_CATEGORICAL.index("role_group")]
    types = x["U_cat"][:, PERSON_CATEGORICAL.index("investor_type")]
    assert (roles == PAD).any() and (types != PAD).all()


def test_needs_training_events(d):
    empty = d[("W1", "train")].subset(d[("W1", "train")].events.head(0))
    with pytest.raises(ValueError, match="no training events"):
        small().fit(empty, None)


def test_ple():
    import torch

    e = ple(torch.tensor([-1.0, 0.5, 1.5, 9.0]), torch.tensor([0.0, 1.0, 2.0]))
    assert e.tolist() == [[0.0, 0.0], [0.5, 0.0], [1.0, 0.5], [1.0, 1.0]]


def test_candidate_has_no_years_cell(d):
    m = small()
    m.fit(d[("W1", "train")], None)
    x = m.tok.encode(next(d[("W1", "val")].batches()).for_scoring(), m.active, with_label=False)
    on = x["C_mask"]
    assert not x["C_num_on"][..., ROUND_NUMERIC.index("years_before")][on].any()
    assert x["C_num_on"][..., ROUND_NUMERIC.index("amount")][on].all()


def test_same_inputs_as_attention_moe(d):
    """B and the AttentionMoE read the same arrays: only the architecture differs."""
    a, n = small(), make_model("AttentionMoE", {}, RANDOM_PIPELINE)
    for m in (a, n):
        m.fit(d[("W1", "train")], None)
    b = next(d[("W1", "val")].batches()).for_scoring()
    xa = a.tok.encode(b, a.active, with_label=False)
    xn = n.tok.encode(b, n.sources, with_label=False)
    assert set(xa) == set(xn) and not [k for k in xa if k.endswith("_inv")]
    for k in xa:
        if k[:2] in ("H_", "C_", "U_"):
            assert np.array_equal(xa[k], xn[k], equal_nan=True), k
    assert a.tok.edges.keys() == n.tok.edges.keys()


def test_candidates_do_not_look_at_each_other(d):
    import torch

    m = small()
    m.fit(d[("W1", "train")], None)
    t = m.tok.encode(next(d[("W1", "val")].batches()).for_scoring(), m.active, with_label=False)
    b = m._batch(t, np.arange(len(t["C_mask"])))
    other = dict(b, C_num=b["C_num"].clone())
    other["C_num"][:, 0] += 5.0
    m.net.eval()
    with torch.no_grad():
        s, z = m.net(b), m.net(other)
    on = b["C_mask"][:, 1:]
    assert torch.allclose(s[:, 1:][on], z[:, 1:][on], atol=1e-5)


def test_access_counts_go_with_their_source(d):
    """prior_network only with the network, prior_org only with the org: in the arrays and in the scores."""
    import torch

    b = next(d[("W1", "val")].batches()).for_scoring()
    for active, gone, kept in (
        (("person", "org", "market"), "network", "org"),
        (("person", "network"), "org", "network"),
    ):
        m = small()
        m.fit(d[("W1", "train")], None, active)
        x = m.tok.encode(b, m.active, with_label=False)
        assert not x[f"C_prior_{gone}"].any() and x[f"C_prior_{kept}"].any()
        t = m._batch(x, np.arange(len(x["C_mask"])))
        m.net.eval()
        with torch.no_grad():
            s = m.net(t)
            changed = {k: m.net(dict(t, **{k: t[k] + 2.0})) for k in (f"C_prior_{gone}", f"C_prior_{kept}")}
        on = t["C_mask"]
        assert torch.equal(changed[f"C_prior_{gone}"][on], s[on])
        assert not torch.allclose(changed[f"C_prior_{kept}"][on], s[on])


def test_popularity_sees_only_the_round_and_the_market(d):
    """g(c) moves with the market, never with the access counts, the histories or the person; the market enters only
    g (q never moves with it); the market shares are PLE cells (edges from the training candidates); without the market g reads none. The combiner reads
    [mean a | mean a*q | u]."""
    import torch

    m = small()
    m.fit(d[("W1", "train")], None)
    t = m.tok.encode(next(d[("W1", "val")].batches()).for_scoring(), m.active, with_label=False)
    b = m._batch(t, np.arange(len(t["C_mask"])))
    changes = {
        "access": dict(b, C_prior_network=b["C_prior_network"] + 2.0, C_prior_org=b["C_prior_org"] + 2.0),
        "history": dict(b, H_num=b["H_num"] + 1.0),
        "person": dict(b, U_num=b["U_num"] + 1.0),
        "market": dict(b, C_mkt=b["C_mkt"] - 1.0),
    }
    got, q = [], []
    hook = m.net.popularity.g.register_forward_hook(lambda mod, inp, out: got.append(out.squeeze(-1)))
    hook_q = m.net.cand.register_forward_hook(lambda mod, inp, out: q.append(out))
    m.net.eval()
    with torch.no_grad():
        for x in (b, *changes.values()):
            m.net(x)
    hook.remove()
    hook_q.remove()
    on = b["C_mask"]
    assert torch.equal(q[0][on], q[4][on])  # the market change: q is the same
    assert q[0].shape[2] == len(m.net.categorical) + len(m.net.numeric)  # [ROW] and the cells, no years before the cut
    same = {k: torch.equal(g[on], got[0][on]) for k, g in zip(changes, got[1:], strict=True)}
    assert same == {"access": True, "history": True, "person": True, "market": False}
    assert m.net.out[0].in_features == 3 * m.d
    no_market = small()
    no_market.fit(d[("W1", "train")], None, ("person", "org", "network"))
    assert {f"market_{a}" for a in m.tok.market} <= set(m.net.cells.num)
    assert no_market.net.popularity.market == ()


def test_one_example_per_chosen_round(d):
    """Training: each chosen round is a positive alone, the event's other chosen rounds are not candidates."""
    import torch

    from pipeline.models.tokens import alone, chosen_pairs

    m = small()
    m.fit(d[("W1", "train")], None)
    t = m.tok.stack([m.tok.encode(b, m.active, with_label=True) for b in d[("W1", "train")].sampled_batches()])
    E, P = chosen_pairs(t)
    assert len(E) == int(t["C_chosen"].sum())
    multi = np.flatnonzero(t["C_chosen"].sum(1) > 1)
    assert len(multi)  # the synthetic data has events with more than one chosen round
    e = multi[0]
    ps = np.flatnonzero(t["C_chosen"][e])
    b = m._batch(t, np.array([e]), np.array([ps[0]]))
    assert b["C_mask"][0, ps[0]] and not b["C_mask"][0, ps[1:]].any()
    assert int(b["C_mask"][0].sum()) == int(t["C_mask"][e].sum()) - (len(ps) - 1)
    assert torch.equal(alone(b, torch.tensor([ps[0]]))["C_mask"], b["C_mask"])


def test_event_weights_and_ndcg():
    """Each event weighs 1 in the loss; NDCG@10 as :func:`pipeline.evaluation.per_event`."""
    from pipeline.models.tokens import chosen_pairs, event_weights, ndcg_at_10

    chosen = np.array([[True, True, False, False], [False, False, True, False]])
    t = {"C_chosen": chosen}
    E, _ = chosen_pairs(t)
    w = event_weights(t, E)
    assert np.allclose(np.bincount(E, w), 1.0)  # 1/2 + 1/2, then 1
    mask = np.array([[True, True, True, True], [True, True, True, False]])
    s = np.array([[0.9, 0.1, 0.5, 0.0], [0.3, 0.2, 0.1, 9.0]])  # the masked 9.0 is not a candidate
    # event 0: positions 1 and 3, ideal 1 and 2; event 1: position 3, ideal 1
    expected = ((1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3)) + 1 / np.log2(4)) / 2
    assert np.isclose(ndcg_at_10(s, chosen, mask), expected)
