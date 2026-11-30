import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
import yaml

from pipeline import events as E
from pipeline import evaluation as V
from pipeline import experiments as X
from synthetic import RANDOM_PIPELINE, make_random_tables

GRIDS = {"lgbm_trees": (10,), "lgbm_leaves": (7,), "lgbm_min_data_in_leaf": 1, "moe_l2_theta": (1.0,)}


@pytest.fixture(scope="module")
def setup():
    t = make_random_tables()
    return t, V.build_choice_data(E.build_events(t, RANDOM_PIPELINE), t, RANDOM_PIPELINE)


def test_experiments_smoke(setup, tmp_path):
    t, d = setup
    summary, best = X.run_validation(d, RANDOM_PIPELINE, GRIDS, ("W1",), tmp_path)
    assert {"random", "NB person", "NB all", "LightGBM 10x7", "MoE l2_theta 1"} <= set(summary["model"])
    assert best == yaml.safe_load((tmp_path / "best.yaml").read_text())
    assert set(best) == {"LightGBM", "MoE"} and best["LightGBM"]["n_estimators"] == 10
    assert (tmp_path / "summary_val.csv").exists() and (tmp_path / "val_W1_LightGBM_10x7" / "positions.parquet").exists()
    abl = X.run_ablations(d, RANDOM_PIPELINE, best, GRIDS, ("W1",), tmp_path)
    assert set(abl["without"]) == {"none", "person", "org", "network", "market"}
    assert (tmp_path / "summary_ablations.csv").exists()
    assert not (tmp_path / "summary_test.csv").exists()


def test_experiments_test_stage(setup, tmp_path):
    t, d = setup
    best = {"LightGBM": {"n_estimators": 10, "num_leaves": 7}, "MoE": {"l2_theta": 1.0}}
    out = X.run_test(d, t, RANDOM_PIPELINE, best, GRIDS, ("W1",), tmp_path)
    assert set(out["evaluation"]) == {"500 candidates", "all candidates"}
    assert set(out["model"]) == {"random", "NB person", "NB org", "NB network", "NB market", "NB all", "LightGBM", "MoE"}
    assert (tmp_path / "summary_test.csv").exists() and (tmp_path / "test_W1_MoE" / "config.yaml").exists()


def test_script_help():
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "run_experiments.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--test" in r.stdout


def test_experiments_models_filter_keeps_other_best(setup, tmp_path):
    t, d = setup
    (tmp_path / "best.yaml").write_text(yaml.safe_dump({"LightGBM": {"n_estimators": 10, "num_leaves": 7}}))
    summary, best = X.run_validation(d, RANDOM_PIPELINE, GRIDS, ("W1",), tmp_path, models=("MoE",))
    assert set(summary["model"]) == {"MoE l2_theta 1"}
    assert best == {"LightGBM": {"n_estimators": 10, "num_leaves": 7}, "MoE": {"l2_theta": 1.0}}   # LightGBM kept from before
    abl = X.run_ablations(d, RANDOM_PIPELINE, best, GRIDS, ("W1",), tmp_path, models=("MoE",))
    assert set(abl["model"]) == {"MoE"}
    out = X.run_test(d, t, RANDOM_PIPELINE, best, GRIDS, ("W1",), tmp_path, models=("NB", "MoE"))
    assert set(out["model"]) == {"NB person", "NB org", "NB network", "NB market", "NB all", "MoE"}


def test_partial_run_keeps_other_summary_rows(setup, tmp_path):
    t, d = setup
    X.run_validation(d, RANDOM_PIPELINE, GRIDS, ("W1",), tmp_path, models=("random",))
    X.run_validation(d, RANDOM_PIPELINE, GRIDS, ("W1",), tmp_path, models=("MoE",))
    X.run_validation(d, RANDOM_PIPELINE, GRIDS, ("W1",), tmp_path, models=("MoE",))   # rerun: replaced, not doubled
    rows = pl.read_csv(tmp_path / "summary_val.csv")
    assert sorted(rows["model"].to_list()) == ["MoE l2_theta 1", "random"]


def test_best_is_chosen_over_the_whole_summary(setup, tmp_path):
    t, d = setup
    X.run_validation(d, RANDOM_PIPELINE, GRIDS, ("W1",), tmp_path, models=("MoE",))          # l2_theta 1
    s = pl.read_csv(tmp_path / "summary_val.csv").with_columns(pl.lit(0.99).alias("MRR mean"))  # make it the best
    s.write_csv(tmp_path / "summary_val.csv")
    _, best = X.run_validation(d, RANDOM_PIPELINE, {**GRIDS, "moe_l2_theta": (1000.0,)}, ("W1",), tmp_path, models=("MoE",))
    assert best["MoE"] == {"l2_theta": 1.0}   # the earlier run stays the best, though it was not rerun
