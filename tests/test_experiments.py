import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
import yaml

from pipeline import evaluation as V
from pipeline import events as E
from pipeline import experiments as X
from pipeline.config import apply_override, parse_override
from synthetic import RANDOM_PIPELINE, make_random_tables

LGBM = "LightGBM n_estimators=10 num_leaves=7"


@pytest.fixture(scope="module")
def setup():
    t = make_random_tables()
    return t, V.build_choice_data(E.build_events(t, RANDOM_PIPELINE), t, RANDOM_PIPELINE)


def test_models_come_from_the_configuration():
    m = X.make_model("LightGBM", {"num_leaves": 7}, apply_override(RANDOM_PIPELINE, {"seeds": {"models": 3}}))
    assert m.params["num_leaves"] == 7 and m.params["min_data_in_leaf"] == 1 and m.params["seed"] == 3
    assert m.n_estimators == RANDOM_PIPELINE["models"]["LightGBM"]["params"]["n_estimators"]  # params, not overridden
    assert X.make_model("MoE", {}, RANDOM_PIPELINE).l2_theta == RANDOM_PIPELINE["models"]["MoE"]["params"]["l2_theta"]
    assert X.grid("LightGBM", RANDOM_PIPELINE) == [{"n_estimators": 10, "num_leaves": 7}]
    assert X.grid("MoE", RANDOM_PIPELINE, quick=True) == [{"l2_theta": 10.0}]
    assert X.run_name("MoE", {"l2_theta": 0.1}) == "MoE l2_theta=0.1"


def test_parse_override():
    assert parse_override(["a.b=1", "a.c=[1, 2]", "d=null", "a.b=x"]) == {"a": {"b": "x", "c": [1, 2]}, "d": None}
    with pytest.raises(ValueError):
        parse_override(["a.b"])


def test_experiments_smoke(setup, tmp_path):
    t, d = setup
    summary, best = X.run_validation(d, RANDOM_PIPELINE, ("W1",), tmp_path)
    assert {"random", "NB person", "NB all", LGBM, "MoE l2_theta=1"} <= set(summary["model"])
    assert best == X.load_best(tmp_path)
    assert set(best) == {"LightGBM", "MoE"} and best["LightGBM"]["n_estimators"] == 10
    assert (tmp_path / "val" / "summary.csv").exists()
    assert (tmp_path / "val" / "W1" / LGBM.replace(" ", "_") / "positions.parquet").exists()
    abl = X.run_ablations(d, RANDOM_PIPELINE, best, ("W1",), tmp_path)
    assert set(abl["without"]) == {"none", "person", "org", "network", "market"}
    assert (tmp_path / "ablations" / "summary.csv").exists() and (
        tmp_path / "ablations" / "W1" / "MoE_without_org"
    ).exists()
    assert not (tmp_path / "test").exists()


def test_quick_grid(setup, tmp_path):
    t, d = setup
    summary, _ = X.run_validation(d, RANDOM_PIPELINE, ("W1",), tmp_path, models=("MoE",), quick=True)
    assert set(summary["model"]) == {"MoE l2_theta=10"}


def test_experiments_test_stage(setup, tmp_path):
    t, d = setup
    best = {"LightGBM": {"n_estimators": 10, "num_leaves": 7}, "MoE": {"l2_theta": 1.0}}
    out = X.run_test(d, t, RANDOM_PIPELINE, best, ("W1",), tmp_path)
    assert set(out["evaluation"]) == {"500 candidates", "all candidates"}
    assert set(out["model"]) == {
        "random",
        "NB person",
        "NB org",
        "NB network",
        "NB market",
        "NB all",
        "LightGBM",
        "MoE",
    }
    assert (tmp_path / "test" / "summary.csv").exists() and (tmp_path / "test" / "W1" / "MoE" / "config.yaml").exists()


def test_script_help():
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "run.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--override" in r.stdout


def test_experiments_models_filter_keeps_other_best(setup, tmp_path):
    t, d = setup
    (tmp_path / "val").mkdir()
    (tmp_path / "val" / "best.yaml").write_text(yaml.safe_dump({"LightGBM": {"n_estimators": 10, "num_leaves": 7}}))
    summary, best = X.run_validation(d, RANDOM_PIPELINE, ("W1",), tmp_path, models=("MoE",))
    assert set(summary["model"]) == {"MoE l2_theta=1"}
    assert best == {
        "LightGBM": {"n_estimators": 10, "num_leaves": 7},
        "MoE": {"l2_theta": 1.0},
    }  # LightGBM kept from before
    abl = X.run_ablations(d, RANDOM_PIPELINE, best, ("W1",), tmp_path, models=("MoE",))
    assert set(abl["model"]) == {"MoE"}
    out = X.run_test(d, t, RANDOM_PIPELINE, best, ("W1",), tmp_path, models=("NB", "MoE"))
    assert set(out["model"]) == {"NB person", "NB org", "NB network", "NB market", "NB all", "MoE"}


def test_partial_run_keeps_other_summary_rows(setup, tmp_path):
    t, d = setup
    X.run_validation(d, RANDOM_PIPELINE, ("W1",), tmp_path, models=("random",))
    X.run_validation(d, RANDOM_PIPELINE, ("W1",), tmp_path, models=("MoE",))
    X.run_validation(d, RANDOM_PIPELINE, ("W1",), tmp_path, models=("MoE",))  # rerun: replaced, not doubled
    rows = pl.read_csv(tmp_path / "val" / "summary.csv")
    assert sorted(rows["model"].to_list()) == ["MoE l2_theta=1", "random"]


def test_best_is_chosen_over_the_whole_summary(setup, tmp_path):
    t, d = setup
    X.run_validation(d, RANDOM_PIPELINE, ("W1",), tmp_path, models=("MoE",))  # l2_theta 1
    path = tmp_path / "val" / "summary.csv"
    pl.read_csv(path).with_columns(pl.lit(0.99).alias("MRR mean")).write_csv(path)  # make it the best
    other = apply_override(RANDOM_PIPELINE, {"models": {"MoE": {"grid": {"l2_theta": [1000.0]}}}})
    _, best = X.run_validation(d, other, ("W1",), tmp_path, models=("MoE",))
    assert best["MoE"] == {"l2_theta": 1.0}  # the earlier run stays the best, though it was not rerun
