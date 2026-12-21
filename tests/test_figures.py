import polars as pl

from pipeline import evaluation as V
from pipeline import events as E
from pipeline import experiments as X
from pipeline import figures
from pipeline.config import apply_override
from synthetic import RANDOM_PIPELINE, make_random_tables


def test_every_figure_from_a_full_set_of_runs(tmp_path):
    p = apply_override(RANDOM_PIPELINE, {"seeds": {"models": [0]}, "evaluation": {"min_group_events": 1}})
    t = make_random_tables()
    events = E.build_events(t, p)
    data = V.build_choice_data(events, t, p)
    for run in X.experiment_runs(p):
        X.execute(run, data, p, tmp_path)
    moe = next((tmp_path / "val" / "W1").glob("AttentionMoE_seed=0"))
    weights = pl.read_parquet(moe / "weights.parquet")
    placebo = pl.read_parquet(moe / "placebo.parquet")
    assert set(placebo["source"]) <= {"person", "org", "network"} and {"true", "shuffled"} <= set(placebo.columns)
    assert weights.select(pl.sum_horizontal(pl.col("^w_.*$")).round(4).unique()).to_series().to_list() == [1.0]
    written = figures.make_all(tmp_path, "val", p, V.groups(events, t, p))
    names = {f.stem for f in written}
    assert {"01_hit_curve", "02_model_differences", "03_ablations_NDCG10", "04_gate_by_investor_type",
            "06_weights_and_ablations", "07_experts_alone", "11_split_by_angel", "14_gate_by_role",
            "15_AUC_by_role_group"} <= names  # fmt: skip
    tests = pl.read_csv(tmp_path / "val" / "figures" / "tests.csv")
    assert {"models", "split", "split, by angel", "ablations, LightGBM", "ablations, Attention MoE",
            "Attention MoE − LightGBM, by investor type"} <= set(tests["family"])  # fmt: skip
    assert set(tests["metric"]) == {"NDCG@10", "AUC"} and (tests["p_holm"] >= tests["p_value"]).all()
    assert all(f.exists() and f.with_suffix(".pdf").exists() for f in written)
