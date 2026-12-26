import numpy as np
import polars as pl
import pytest
import torch

from pipeline import evaluation as V
from pipeline import events as E
from pipeline.experiments import make_model
from pipeline.features.event import event_features
from pipeline.models.base import SourceWeighted
from synthetic import RANDOM_PIPELINE, make_random_tables

W = ["w_person", "w_org", "w_network"]


@pytest.fixture(scope="module")
def t():
    return make_random_tables()


@pytest.fixture(scope="module")
def d(t):
    return V.build_choice_data(E.build_events(t, RANDOM_PIPELINE), t, RANDOM_PIPELINE)


def small(**kw):
    return make_model("AttentionMoE", kw, RANDOM_PIPELINE)


@pytest.fixture(scope="module")
def fitted(d):
    m = small()
    m.fit(d[("W1", "train")], None)
    return m


def test_validate_scores_every_event(d):
    pos = V.validate(small(), d, "W1")
    assert set(pos["event_id"]) == set(d[("W1", "val")].events["event_id"]) and pos["position"].min() >= 1


def test_scores_every_candidate_without_the_answer(d, fitted):
    b = next(d[("W1", "val")].batches())
    s = fitted.score(b.for_scoring())
    assert s.height == b.candidates.height and s["score"].is_finite().all()
    assert s["score"].equals(fitted.score(b)["score"])  # the labels, when there, change nothing


def test_gate_weights(d, fitted):
    assert isinstance(fitted, SourceWeighted)
    val = d[("W1", "val")]
    w = fitted.source_weights(val).join(event_features(val), on="event_id")
    assert w.height == val.events.height
    assert (w.select(pl.sum_horizontal(W)).to_series() - 1).abs().max() < 1e-5
    assert w.filter(pl.col("n_org") == 0)["w_org"].max() == 0
    assert w.filter(pl.col("n_person") == 0)["w_person"].max() in (0, None)


def test_shared_gate_gives_everyone_the_same_weights(d):
    """gate: shared: the weights do not depend on the person, only on which sources have a history."""
    m = small(gate="shared")
    m.fit(d[("W1", "train")], None)
    w = m.source_weights(d[("W1", "val")])
    full = w.filter(pl.all_horizontal(pl.col(W) > 0)).select(W)
    assert full.height > 1 and (full.max() - full.min()).max_horizontal().item() < 1e-6
    with pytest.raises(ValueError, match="gate"):
        small(gate="by type")


def test_inactive_source_and_single_source(d):
    m = small()
    m.fit(d[("W1", "train")], None, ("person", "market"))
    w = m.source_weights(d[("W1", "val")])
    assert (w.select("w_org", "w_network").to_numpy() == 0).all()
    one = small()
    one.fit(d[("W1", "train")], None, ("person",))
    assert np.allclose(one.source_weights(d[("W1", "val")])["w_person"], 1)  # the mixture is that expert


def test_no_market_expert(d, fitted):
    """The market is not an expert: the gate weighs the sources with a history only."""
    from pipeline.tracking import gate_tables

    assert fitted.experts == ("person", "org", "network") and "market" in fitted.sources
    assert fitted.net.gate.weight.shape[0] == 3
    assert set(gate_tables(fitted, d[("W1", "val")])) == {"gate_by_investor_type"}
    assert "w_market" not in fitted.source_weights(d[("W1", "val")]).columns
    with pytest.raises(ValueError, match="no active source with a history"):
        small().fit(d[("W1", "train")], None, ("market",))


def changed_experts(m, b, other) -> list[bool]:
    """Which experts' log P_s change from batch ``b`` to ``other``."""
    m.net.eval()
    with torch.no_grad():
        a, z = m.net.experts(b), m.net.experts(other)
    on = b["C_mask"]
    return [(a[..., j][on] - z[..., j][on]).abs().max().item() > 1e-6 for j in range(len(m.experts))]


def test_popularity_is_shared_and_sees_only_the_round_and_the_market(d, fitted):
    """g(c) is the same in every expert: it moves with the market, never with the histories or the person. The market enters only g: no expert's q moves with it. The market shares are PLE cells; without the market g reads none."""
    t = fitted._arrays(next(d[("W1", "val")].batches()).for_scoring(), with_label=False)
    b = fitted._batch(t, np.arange(len(t["C_mask"])))
    changes = {
        "history": dict(b, H_num=b["H_num"] + 1.0),
        "person": dict(b, U_num=b["U_num"] + 1.0),
        "market": dict(b, C_mkt=b["C_mkt"] - 1.0),
    }
    got = []
    hook = fitted.net.popularity.g.register_forward_hook(lambda mod, inp, out: got.append(out.squeeze(-1)))
    fitted.net.eval()
    with torch.no_grad():
        for x in (b, *changes.values()):
            fitted.net.experts(x)
    hook.remove()
    on = b["C_mask"]
    assert len(got) == 1 + len(changes)  # one g per pass, shared by the three experts
    same = {k: torch.equal(g[on], got[0][on]) for k, g in zip(changes, got[1:], strict=True)}
    assert same == {"history": True, "person": True, "market": False}
    assert changed_experts(fitted, b, changes["market"]) == [True] * 3  # the market reaches every expert, through g
    q = []
    hooks = [c.register_forward_hook(lambda mod, inp, out: q.append(out)) for c in fitted.net.cand.values()]
    with torch.no_grad():
        fitted.net.experts(b)
        fitted.net.experts(changes["market"])
    for h in hooks:
        h.remove()
    n = len(hooks)
    assert all(torch.equal(q[i][on], q[n + i][on]) for i in range(n))  # but never through q
    no_market = small()
    no_market.fit(d[("W1", "train")], None, ("person", "org", "network"))
    assert no_market.net.popularity.market == ()


def test_each_expert_reads_only_its_cells_of_the_person_row(d, fitted):
    from pipeline.models.tokens import PERSON_NUMERIC

    t = fitted._arrays(next(d[("W1", "val")].batches()).for_scoring(), with_label=False)
    b = fitted._batch(t, np.arange(len(t["C_mask"])))
    readers = {
        "n_person": ["person"],
        "n_org": ["org"],
        "org_size": ["org"],
        "org_median_round_amount": ["org"],
        "n_network": ["network"],
        "years_since_last": ["person", "org", "network"],
    }
    for cell, who in readers.items():
        u = b["U_num"].clone()
        u[:, PERSON_NUMERIC.index(cell)] = 0.0  # below the bins (the synthetic sizes sit at the top one, max_len)
        assert changed_experts(fitted, b, dict(b, U_num=u)) == [s in who for s in fitted.experts], cell
    role = b["U_cat"].clone()
    role[:] = 1  # every categorical cell of the person row unseen: every expert reads them
    assert changed_experts(fitted, b, dict(b, U_cat=role)) == [True] * 3


def test_no_ids_and_no_access_counts(d, fitted):
    t = fitted._arrays(next(d[("W1", "val")].batches()).for_scoring(), with_label=False)
    assert not [k for k in t if k.endswith("_inv") or "prior" in k]


def test_deterministic(d, fitted):
    m = small()
    m.fit(d[("W1", "train")], None)
    b = next(d[("W1", "val")].batches()).for_scoring()
    assert np.allclose(m.score(b)["score"], fitted.score(b)["score"])


def test_placebo_person(d):
    # trained enough to read the person's favourite group (the tiny default barely moves the scores)
    m = small(lr=0.01, max_epochs=6, warmup_epochs=4, d_model=16, early_stopping_quarters=0)
    m.fit(d[("W1", "train")], None)
    p = m.placebo(d[("W1", "test")], "person")
    assert p["chosen_rounds"] > 0 and p["true"] > p["shuffled"]


def test_alone(d, fitted):
    """g alone and each expert alone, in AUC, on the events where the expert's source has a history."""
    a = fitted.alone(d[("W1", "val")])
    assert a["source"].to_list() == list(fitted.experts)
    assert a.filter(pl.col("chosen_rounds") > 0)[["g", "expert"]].to_numpy().min() >= 0


def test_chosen_auc():
    from pipeline.models.attention_moe import chosen_auc

    s = np.array([[3.0, 1.0, 2.0, -np.inf], [0.0, 0.0, 1.0, 2.0]])
    assert np.allclose(chosen_auc(s, np.array([0, 0])), [1.0, 1 / 6])


def test_placebo_shuffles_the_history_cells():
    """The org's history moves with its size, org size and median round; the years since the last round stay."""
    from pipeline.models.attention_moe import shuffle_history
    from pipeline.models.tokens import PERSON_NUMERIC

    t = {k: np.arange(3)[:, None] * np.ones((3, 4)) for k in ("H_cat", "H_num", "H_num_on", "H_src", "H_mask")}
    t |= {k: np.arange(3)[:, None] * 10 + np.arange(len(PERSON_NUMERIC)) for k in ("U_num", "U_num_on")}
    out = shuffle_history(t, np.array([0, 1]), np.array([1, 0]), "org")
    col = {c: PERSON_NUMERIC.index(c) for c in PERSON_NUMERIC}
    assert out["H_num"][0, 0] == 1 and out["H_num"][2, 0] == 2
    for c in ("n_org", "org_size", "org_median_round_amount"):
        assert out["U_num"][0, col[c]] == t["U_num"][1, col[c]]
    for c in ("n_person", "n_network", "years_since_last"):
        assert out["U_num"][0, col[c]] == t["U_num"][0, col[c]]


def test_candidates_do_not_look_at_each_other(d, fitted):
    t = fitted._arrays(next(d[("W1", "val")].batches()).for_scoring(), with_label=False)
    b = fitted._batch(t, np.arange(len(t["C_mask"])))
    other = dict(b, C_num=b["C_num"].clone())
    other["C_num"][:, 0] += 5.0  # change only the first candidate of every event
    fitted.net.eval()
    with torch.no_grad():
        a, z = fitted.net.experts(b), fitted.net.experts(other)
    on = b["C_mask"][:, 1:] & b["C_mask"][:, 1:2]
    # log-softmax shifts every candidate alike: the gaps between the other candidates stay the same
    gap = lambda s: s[:, 1:] - s[:, 1:2]  # noqa: E731
    assert torch.allclose(gap(a)[on], gap(z)[on], atol=1e-4)
    assert not torch.allclose(a[:, 0], z[:, 0], atol=1e-4)


def test_gate_one_hot_has_no_null_category(d):
    """A null role (an angel, no org) is all zeros in the gate inputs: angels are already ``investor_type``."""
    from pipeline.models.attention_moe import GateInputs

    g = GateInputs()
    train = d[("W1", "train")]
    ids, X, _ = g(train, ("person", "org", "network"), fit=True)
    assert all(None not in v for v in g.categories.values())
    roles = event_features(train).sort("event_id")["role_group"]
    assert roles.null_count() > 0
    start = X.shape[1] - len(g.categories["role_group"])
    assert X[roles.is_null().to_numpy(), start:].sum() == 0
    _, without_org, _ = GateInputs()(train, ("person", "network"), fit=True)
    assert without_org.shape[1] == X.shape[1] - 5  # n_org, org_size and the median amount, each with its flag


@pytest.fixture(scope="module", params=["mlp", "row"])
def gated(d, request):
    m = small(gate=request.param)
    m.fit(d[("W1", "train")], None)
    return m


def test_other_gate_weights(d, gated):
    """gate: mlp and row: the weights sum to 1 over the sources with a history, 0 for empty and inactive sources,
    1 for the only expert, whose log P is then the mixture's."""
    val = d[("W1", "val")]
    w = gated.source_weights(val).join(event_features(val), on="event_id")
    assert w.height == val.events.height
    assert (w.select(pl.sum_horizontal(W)).to_series() - 1).abs().max() < 1e-5
    assert w.filter(pl.col("n_org") == 0)["w_org"].max() == 0
    assert w.filter(pl.col("n_network") == 0)["w_network"].max() in (0, None)
    m = small(gate=gated.gate)
    m.fit(d[("W1", "train")], None, ("person", "network", "market"))
    assert (m.source_weights(val)["w_org"] == 0).all()
    one = small(gate=gated.gate)
    one.fit(d[("W1", "train")], None, ("org",))
    assert np.allclose(one.source_weights(val)["w_org"], 1)
    b = one._batch(one._arrays(next(val.batches()), with_label=False), np.arange(3))
    one.net.eval()
    with torch.no_grad():
        assert torch.allclose(one.net(b), one.net.experts(b)[..., 0])


def test_other_gates_read_neither_histories_nor_candidates(d, gated):
    t = gated._arrays(next(d[("W1", "val")].batches()).for_scoring(), with_label=False)
    b = gated._batch(t, np.arange(len(t["C_mask"])))
    other = dict(b, H_num=b["H_num"] + 1.0, H_cat=torch.zeros_like(b["H_cat"]), C_num=b["C_num"] + 5.0)
    other["C_cat"] = torch.zeros_like(b["C_cat"])
    moved = dict(b, G_x=b["G_x"] + 1.0) if gated.gate == "mlp" else dict(b, U_num=b["U_num"] + 1.0)
    gated.net.eval()
    with torch.no_grad():
        assert torch.equal(gated.net.log_weights(b), gated.net.log_weights(other))
        assert not torch.equal(gated.net.log_weights(b), gated.net.log_weights(moved))  # it reads the person


def test_row_gate_reads_the_whole_person_row_but_the_inactive_cells(d):
    """gate: row reads every cell of the person row (not only one source's, as the experts' u_s); without the org
    its cells are off in the row the gate reads, so changing them changes nothing."""
    from pipeline.models.tokens import PERSON_NUMERIC

    val = next(d[("W1", "val")].batches()).for_scoring()
    full = small(gate="row")
    full.fit(d[("W1", "train")], None)
    no_org = small(gate="row")
    no_org.fit(d[("W1", "train")], None, ("person", "network", "market"))
    for m, changes in ((full, True), (no_org, False)):
        b = m._batch(m._arrays(val, with_label=False), np.arange(8))
        m.net.eval()
        for cell in ("n_org", "org_size", "org_median_round_amount"):
            u = b["U_num"].clone()
            u[:, PERSON_NUMERIC.index(cell)] = 0.0  # below the bins (the synthetic sizes sit at the top one)
            with torch.no_grad():
                moved = not torch.equal(m.net.person_row(b), m.net.person_row(dict(b, U_num=u)))
            assert moved == changes, cell
    with torch.no_grad():
        u = b["U_num"].clone()
        u[:, PERSON_NUMERIC.index("n_person")] = 0.0
        assert not torch.equal(no_org.net.person_row(b), no_org.net.person_row(dict(b, U_num=u)))


@pytest.mark.parametrize("gate", ["personal", "mlp", "row"])
def test_gate_starts_uniform(d, gate):
    m = small(gate=gate, max_epochs=0, warmup_epochs=0, early_stopping_quarters=0)
    m.fit(d[("W1", "train")], None)
    val = d[("W1", "val")]
    _, _, mask = m.gate_inputs(val, m.experts)
    w = m.source_weights(val).select(W).to_numpy()
    assert np.allclose(w, mask / mask.sum(1, keepdims=True), atol=1e-6)


def test_responsibilities_sum_to_one(d, fitted, gated):
    for m in (fitted, gated):
        _responsibilities_sum_to_one(d, m)


def _responsibilities_sum_to_one(d, m):
    val = d[("W1", "val")]
    r = m.responsibilities(val)
    lp = r.select(f"log_p_{s}" for s in ("person", "org", "network")).to_numpy().astype(float)
    w = r.select(W).to_numpy().astype(float)
    assert (np.isnan(lp) == np.isnan(w)).all() and (~np.isnan(lp)).any(1).all()
    assert np.nanmax(lp) <= 1e-6
    num = np.where(np.isnan(w), 0.0, w * np.exp(np.nan_to_num(lp, nan=-np.inf)))
    rho = num / num.sum(1, keepdims=True)
    assert np.allclose(rho.sum(1), 1)
    weights = m.source_weights(val).select("event_id", *W)
    joined = r.join(weights, on="event_id", suffix="_gate")
    for c in W:
        assert np.allclose(joined[c].fill_null(0).to_numpy(), joined[f"{c}_gate"].to_numpy(), atol=1e-5)
    chosen = val.candidates.filter(pl.col("is_chosen")).select("event_id", "round_id")
    assert r.select("event_id", "round_id").sort(pl.all()).equals(chosen.sort(pl.all()))
