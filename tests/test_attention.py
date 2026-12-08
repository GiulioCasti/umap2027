import numpy as np
import polars as pl
import pytest

from pipeline import evaluation as V
from pipeline import events as E
from pipeline.experiments import make_model
from pipeline.models.tokens import ROUND_NUMERIC, TOKEN_SOURCES, padded, ple, prior_investors
from synthetic import RANDOM_PIPELINE, make_random_tables


@pytest.fixture(scope="module")
def t():
    return make_random_tables()


@pytest.fixture(scope="module")
def d(t):
    return V.build_choice_data(E.build_events(t, RANDOM_PIPELINE), t, RANDOM_PIPELINE)


def small():
    return make_model("Attention", {}, RANDOM_PIPELINE)


def test_padded():
    out = padded(pl.Series([[3, 4], [], None, [5]]), 3)
    assert out.tolist() == [[3, 4, 0], [0, 0, 0], [0, 0, 0], [5, 0, 0]]


def test_prior_investors_only_before_cut(t):
    r = t["rounds"].sort("date")
    company = r.group_by("company_id").len().filter(pl.col("len") >= 2)["company_id"][0]
    rounds = r.filter(pl.col("company_id") == company)
    last = rounds.row(-1, named=True)
    cut = last["date"]
    codes = (
        t["org_rounds"]
        .select("org_id")
        .unique()
        .with_row_index("code", offset=2)
        .select("org_id", pl.col("code").cast(pl.Int32))
    )
    got = prior_investors(pl.DataFrame({"row": [0], "round_id": [last["round_id"]], "cut": [cut]}), t, codes)
    before = rounds.filter(pl.col("date") < cut)["round_id"]
    want = (
        t["org_rounds"]
        .filter(pl.col("round_id").is_in(before.implode()))
        .join(codes, on="org_id")["code"]
        .unique()
        .sort()
    )
    assert (got["inv"][0].to_list() if got.height else []) == want.to_list()


def test_validate_scores_every_event(d):
    pos = V.validate(small(), d, "W1")
    assert set(pos["event_id"]) == set(d[("W1", "val")].events["event_id"]) and pos["position"].min() >= 1


def test_ablation_drops_tokens(d):
    m = small()
    m.fit(d[("W1", "train")], None, ("person", "market"))
    b = next(d[("W1", "val")].batches())
    x = m.tok.encode(b.for_scoring(), m.active, with_label=False)
    assert x["H_mask"].shape[1] == m.max_len["person"]
    assert set(np.unique(x["H_src"][x["H_mask"]])) <= {TOKEN_SOURCES.index("person")}
    assert m.score(b.for_scoring()).height == b.candidates.height


def test_without_market_zeroes_its_columns(d):
    m = small()
    m.fit(d[("W1", "train")], None, ("person", "org", "network"))
    x = m.tok.encode(next(d[("W1", "val")].batches()).for_scoring(), m.active, with_label=False)
    assert not x["C_mkt"].any()


def test_history_years_limits_tokens(d):
    m = small()
    m.history_years = 1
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


def test_needs_training_events(d):
    empty = d[("W1", "train")].subset(d[("W1", "train")].events.head(0))
    with pytest.raises(ValueError, match="no training events"):
        small().fit(empty, None)


def test_ple():
    import torch

    e = ple(torch.tensor([-1.0, 0.5, 1.5, 9.0]), torch.tensor([0.0, 1.0, 2.0]))
    assert e.tolist() == [[0.0, 0.0], [0.5, 0.0], [1.0, 0.5], [1.0, 1.0]]


def test_candidate_has_no_lead_or_years_cell(d):
    m = small()
    m.fit(d[("W1", "train")], None)
    x = m.tok.encode(next(d[("W1", "val")].batches()).for_scoring(), m.active, with_label=False)
    on = x["C_mask"]
    assert (x["C_cat"][..., 4][on] == 0).all()
    assert not x["C_num_on"][..., ROUND_NUMERIC.index("years_before")][on].any()
    assert x["C_num_on"][..., ROUND_NUMERIC.index("amount")][on].all()
