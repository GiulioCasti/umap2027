import shutil

import matplotlib.pyplot as plt
import polars as pl
import pytest

from pipeline import analysis as A
from pipeline import evaluation as V
from pipeline import events as E
from pipeline import experiments as X
from pipeline import figures as F
from pipeline.config import apply_override
from synthetic import RANDOM_PIPELINE, make_random_tables

BOTH = ["AttentionMoE", "LightGBM"]


@pytest.fixture(scope="module")
def run_all(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    p = apply_override(RANDOM_PIPELINE, {"seeds": {"models": [0]}, "evaluation": {"min_group_events": 1}})
    t = make_random_tables()
    events = E.build_events(t, p)
    data = V.build_choice_data(events, t, p)
    for run in X.experiment_runs(p):
        X.execute(run, data, p, out)
    return A.Results(out, "val", p, V.groups(events, t, p)), data


def test_the_tables_and_figures_of_every_question(run_all):
    R, _ = run_all
    assert R.missing() == []
    rq1 = R.pipeline["sweeps"]["experiments"]["blocks"]["rq1"]
    table = A.metrics_table(R, rq1)
    assert set(table["model"]) == set(rq1) and set(table["metric"]) == set(V.METRICS)
    fund = A.with_fund(R)
    assert 0 < fund.height < R.events("W1").height  # some people have no fund history
    band = A.weights(R, ["history_band"], fund)
    assert band.group_by("history_band").agg(pl.col("mean").sum().round(4))["mean"].unique().to_list() == [1.0]
    lost, lost_band = A.ablations(R, BOTH, A.GATED), A.ablations(R, BOTH, A.GATED, "history_band", fund)
    assert (
        lost_band.schema["history_band"] == R.groups.schema["history_band"]
    )  # the bands keep their order: 2 before 10+
    first, *_, last = band["history_band"].unique().sort().to_list()
    contrast = A.contrast(R, "org", "history_band", first, last, fund, BOTH)
    assert contrast["measure"].to_list() == ["gate weight", *(f"AUC lost, {m}" for m in BOTH)]
    assert (contrast["diff"] - (contrast["mean_first"] - contrast["mean_last"])).abs().max() < 1e-9
    # the contrast is the difference of what the tables by band show
    w = {r["history_band"]: r["mean"] for r in band.filter(pl.col("source") == "org").iter_rows(named=True)}
    assert contrast["diff"][0] == pytest.approx(w[first] - w[last], abs=1e-6)

    tests = A.tests_table({
        "RQ1": A.differences(R, [("LightGBM", "LightGBM without history")]), "RQ2": lost, "RQ3": contrast,
        "types": A.differences(R, [tuple(BOTH)], "investor_type"),
    })  # fmt: skip
    assert set(tests["family"]) == {"RQ1", "RQ2", "RQ3", "types"} and (tests["p_holm"] >= tests["p_value"]).all()
    assert tests.filter(pl.col("family") == "types")["group"].null_count() == 0

    figs = {
        "hit_curve": F.hit_curve(R, rq1),
        "experts_alone": F.experts_alone(A.experts_alone(R)),
        "weights_and_ablations": F.weights_and_ablations(A.weights(R), lost),
        "weights_by_experience": F.weights_by_experience(band),
        "losses_by_experience": F.losses_by_experience(lost_band, "LightGBM"),
        "weights_by_role": F.weights_by_role(A.weights(R, ["history_band", "role_group"], fund), "org"),
        "weights_by_type": F.weights_by_type(A.weights(R, ["investor_type"])),
        "by_quarter": F.by_quarter(R, BOTH),
    }
    for name, fig in figs.items():
        F.save(fig, name, R)
        plt.close(fig)
        assert (R.root / "figures" / f"{name}.png").exists() and (R.root / "figures" / f"{name}.pdf").exists()


def test_missing_runs_are_named(run_all):
    R, _ = run_all
    two = apply_override(R.pipeline, {"seeds": {"models": [0, 1]}})
    less = A.Results(R.out, "val", two, R.groups)
    assert less.missing(["robustness"]) == ["W1 AttentionMoE split seed 1", "W1 AttentionMoE shared gate seed 1"]
    with pytest.raises(FileNotFoundError, match="Neural"):
        R.positions("W1", "Neural")


def test_the_weights_of_two_seeds_and_the_shared_gate(run_all, tmp_path):
    R, _ = run_all
    out = tmp_path / "results"
    shutil.copytree(R.out, out)
    root = out / "val" / "W1"
    (root / X.folder("AttentionMoE", 1)).mkdir()
    w = pl.read_parquet(root / X.folder("AttentionMoE", 0) / "weights.parquet")
    resp = pl.read_parquet(root / X.folder("AttentionMoE", 0) / "responsibilities.parquet")
    assert {"event_id", "round_id", "seed", "log_p_org", "w_org"} <= set(resp.columns)
    w.with_columns(pl.lit(1, w.schema["seed"]).alias("seed")).write_parquet(
        root / X.folder("AttentionMoE", 1) / "weights.parquet"
    )
    same = A.weight_stability(A.Results(out, "val", R.pipeline, R.groups)).filter(pl.col("window") == "W1")
    assert set(same["source"]) == set(A.GATED) and (same["seed_a"] == 0).all() and (same["seed_b"] == 1).all()
    assert same["mean_abs_diff"].max() == 0 and same.filter(pl.col("events") > 1)["corr"].drop_nulls().min() > 0.999
    assert A.weight_stability(R).is_empty()  # one seed: no pair
    gate = A.differences(R, [("AttentionMoE shared gate", "AttentionMoE")])
    assert set(gate["window"]) == set(R.windows) and set(A.TESTED) <= set(gate["metric"])


def test_without_history_only_the_market_is_left(run_all):
    """The same as a configuration with the market as the only source."""
    R, data = run_all
    p = apply_override(R.pipeline, {"sources": ["market"]})
    t = make_random_tables()
    alone = V.validate(X.make_model("LightGBM", {}, p), V.build_choice_data(E.build_events(t, p), t, p), "W1")
    pos = R.positions("W1", "LightGBM without history").drop("seed")
    assert pos.sort("event_id", "round_id").equals(alone.select(pos.columns).sort("event_id", "round_id"))
