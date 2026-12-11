import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from pipeline import evaluation as V
from pipeline import events as E
from pipeline import experiments as X
from pipeline.config import apply_override, parse_override
from synthetic import RANDOM_PIPELINE, make_random_tables

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def d():
    t = make_random_tables()
    return V.build_choice_data(E.build_events(t, RANDOM_PIPELINE), t, RANDOM_PIPELINE)


def test_models_come_from_the_configuration():
    m = X.make_model("LightGBM", {"num_leaves": 3}, RANDOM_PIPELINE, seed=3)
    assert m.params["num_leaves"] == 3 and m.params["min_data_in_leaf"] == 1 and m.params["seed"] == 3
    assert m.n_estimators == 10  # params, not overridden
    assert (
        X.make_model("LightGBM", {}, apply_override(RANDOM_PIPELINE, {"seeds": {"models": [4, 5]}})).params["seed"] == 4
    )  # default: the first of seeds.models
    m = X.make_model("AttentionMoE", {}, RANDOM_PIPELINE, seed=3)
    assert m.d == 8 and m.seed == 3  # d_model from params
    assert X.make_model("Attention", {"layers": 3}, RANDOM_PIPELINE).layers == 3
    assert X.make_model("random", {}, RANDOM_PIPELINE).name == "random"
    r0, r1 = (X.make_model("random", {}, RANDOM_PIPELINE, seed=k).rng.random() for k in (0, 1))
    assert r0 != r1  # the random score changes with the seed
    space = {
        "a": {"values": [1, 2]},
        "b": {"distribution": "int_uniform", "min": 3, "max": 5},
        "c": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.1},
        "d": {"distribution": "uniform", "min": 0.0, "max": 1.0},
    }
    points = X.draw(space, 50, seed=0)
    assert points == X.draw(space, 50, seed=0) and points != X.draw(space, 50, seed=1)
    assert all(p["a"] in (1, 2) and 0.01 <= p["c"] <= 0.1 and 0 <= p["d"] <= 1 for p in points)
    assert {p["b"] for p in points} == {3, 4, 5}  # int_uniform includes both ends
    assert X.run_name("AttentionMoE", {"lr": 0.0005}) == "AttentionMoE lr=0.0005"


def test_the_lists_of_runs():
    search = X.search_runs(RANDOM_PIPELINE, "LightGBM")
    assert len(search) == 3  # sweeps.search.runs
    assert {(r["stage"], r["window"], r["seed"]) for r in search} == {("search", "W1", 7)}  # seeds.search only
    assert all(set(r["settings"]) == set(RANDOM_PIPELINE["models"]["LightGBM"]["space"]) for r in search)
    exp = X.experiment_runs(RANDOM_PIPELINE, "val")
    names = [X.name(r) for r in exp]
    assert names[:3] == ["random", "LightGBM", "LightGBM without person"] and "AttentionMoE without market" in names
    assert all(r["settings"] == {} for r in exp)  # experiments use the params
    no_abl = apply_override(RANDOM_PIPELINE, {"sweeps": {"experiments": {"ablations": []}}})
    assert [(X.name(r), r["seed"]) for r in X.experiment_runs(no_abl, "test")] == [
        (m, k) for k in (0, 1) for m in ("random", "LightGBM", "AttentionMoE", "Attention")
    ]
    one = apply_override(no_abl, {"sweeps": {"experiments": {"models": ["AttentionMoE"]}}})
    assert [X.name(r) for r in X.experiment_runs(one)] == ["AttentionMoE", "AttentionMoE"]
    with pytest.raises(ValueError):
        X.experiment_runs(apply_override(no_abl, {"sweeps": {"experiments": {"models": ["Neural"]}}}))
    two = apply_override(no_abl, {"sweeps": {"experiments": {"models": ["LightGBM"], "ablations": ["person", "org"]}}})
    assert [X.name(r) for r in X.experiment_runs(two) if r["seed"] == 0] == [
        "LightGBM",
        "LightGBM without person",
        "LightGBM without org",
    ]
    with pytest.raises(ValueError):
        X.experiment_runs(apply_override(no_abl, {"sweeps": {"experiments": {"ablations": ["team"]}}}))


def test_every_model_runs_once_per_seed():
    seeds = RANDOM_PIPELINE["seeds"]["models"]
    exp = X.experiment_runs(RANDOM_PIPELINE)
    models = {X.name(r) for r in exp}
    assert len(models) == 1 + 3 * 5 and len(exp) == len(models) * len(seeds)  # random + 3 families x 5 ablations
    assert sorted((X.name(r), r["seed"]) for r in exp) == sorted((m, k) for m in models for k in seeds)
    assert {r["seed"] for r in X.search_runs(RANDOM_PIPELINE, "LightGBM")} == {7}  # not one of seeds.models
    quick = apply_override(RANDOM_PIPELINE, parse_override(["seeds.models=[0]"]))
    assert len(X.experiment_runs(quick)) == len(models)


def test_execute_saves_positions_and_summary(d, tmp_path):
    got = []
    point = X.search_runs(RANDOM_PIPELINE, "LightGBM")[0]
    for r in [point, *X.experiment_runs(RANDOM_PIPELINE)[:3]]:
        X.execute(r, d, RANDOM_PIPELINE, tmp_path, log=lambda pos, m, data, extra: got.append((pos.height, extra)))
    assert (tmp_path / "search" / "W1" / X.folder(X.name(point), 7) / "positions.parquet").exists()
    assert (tmp_path / "val" / "W1" / "LightGBM_without_person_seed=0" / "config.yaml").exists()
    s = pl.read_csv(tmp_path / "val" / "summary.csv")
    assert s["model"].to_list() == ["random", "LightGBM", "LightGBM without person"] and s["seed"].to_list() == [0] * 3
    assert all(n == d[("W1", "val")].events["choices"].list.len().sum() and "seconds" in e for n, e in got)
    s = pl.read_csv(tmp_path / "search" / "summary.csv")
    assert s["evaluation"].to_list() == ["9 candidates"]  # the search is scored like every run (eval_sampler)
    X.execute(X.experiment_runs(RANDOM_PIPELINE)[0], d, RANDOM_PIPELINE, tmp_path)  # rerun: replaced, not doubled
    assert pl.read_csv(tmp_path / "val" / "summary.csv").height == 3
    assert X.best(tmp_path, "LightGBM") == point["settings"]
    second = next(r for r in X.experiment_runs(RANDOM_PIPELINE) if r["model"] == "random" and r["seed"] == 1)
    X.execute(second, d, RANDOM_PIPELINE, tmp_path)  # another seed: a row of its own
    assert pl.read_csv(tmp_path / "val" / "summary.csv").height == 4
    pos = X.load_positions(tmp_path, "val", "W1", "random")  # both seeds
    assert pos["seed"].unique().sort().to_list() == [0, 1]
    assert pos.height == 2 * d[("W1", "val")].events["choices"].list.len().sum()
    assert V.metrics(pos, RANDOM_PIPELINE).height == len(V.METRICS)


def test_best_averages_the_seeds(tmp_path):
    # a=1 has the best single seed, a=2 the best mean over the seeds (0.6 against 0.5)
    a, seed, mrr = [1, 1, 2, 2], [0, 1, 0, 1], [0.9, 0.1, 0.6, 0.6]
    (tmp_path / "search").mkdir()
    pl.DataFrame(
        {
            "model": [f"LightGBM a={x}" for x in a],
            "seed": seed,
            "NDCG@10 mean": mrr,
            "settings": [json.dumps({"a": x}) for x in a],
        }
    ).write_csv(tmp_path / "search" / "summary.csv")
    assert X.best(tmp_path, "LightGBM") == {"a": 2}


def test_execute_test_stage(d, tmp_path):
    extras = []
    rows = X.execute(X.experiment_runs(RANDOM_PIPELINE, "test")[0], d, RANDOM_PIPELINE, tmp_path,
                     log=lambda pos, m, data, extra: extras.append(extra))  # fmt: skip
    assert [r["evaluation"] for r in rows] == ["9 candidates"]  # candidates.eval_sampler of the tests
    assert "seconds" in extras[0] and (tmp_path / "test" / "W1" / "random_seed=0").exists()


def test_sweeps_hand_back_the_runs():
    exp = X.experiment_sweep(RANDOM_PIPELINE, "val", "main")
    assert exp["method"] == "grid" and len(exp["parameters"]["run"]["values"]) == 16 * 2  # every run, both seeds
    config = {k: v.get("value") for k, v in exp["parameters"].items() if "value" in v}
    for value, run in zip(exp["parameters"]["run"]["values"], X.experiment_runs(RANDOM_PIPELINE), strict=True):
        assert X.run_from_sweep({**config, "run": value}, RANDOM_PIPELINE) == run
    search = X.search_sweep(RANDOM_PIPELINE, "LightGBM", "main")
    assert search["parameters"]["n_estimators"] == {"values": [5, 10]} and search["parameters"]["window"] == {
        "value": "W1"
    }
    assert search["method"] == "bayes" and search["run_cap"] == 3 and "seed" not in search["parameters"]
    settings = {
        "n_estimators": 10,
        "num_leaves": 7,
        "learning_rate": 0.1,
        "min_data_in_leaf": 1,
        "objective": "rank_xendcg",
    }
    point = {k: v["value"] for k, v in search["parameters"].items() if "value" in v} | settings
    assert X.run_from_sweep(point, RANDOM_PIPELINE) == {
        "stage": "search", "window": "W1", "model": "LightGBM", "settings": settings, "without": "none", "seed": 7,
    }  # fmt: skip
    other = apply_override(RANDOM_PIPELINE, {"seeds": {"models": [9]}})
    with pytest.raises(ValueError, match="another configuration"):
        X.run_from_sweep(point, other)


def test_parse_override():
    assert parse_override(["a.b=1", "a.c=[1, 2]", "d=null", "a.b=x"]) == {"a": {"b": "x", "c": [1, 2]}, "d": None}
    with pytest.raises(ValueError):
        parse_override(["a.b"])


def test_script():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--sweep-id" in r.stdout
    spec = importlib.util.spec_from_file_location("run_script", ROOT / "scripts" / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    assert run.variant_name(run.parse_args(["experiments"])) == "main"
    assert run.variant_name(run.parse_args(["experiments", "--out", "results/variants/market"])) == "market"
    assert run.variant_name(run.parse_args(["search", "--model", "LightGBM", "--variant", "seed1"])) == "seed1"
    with pytest.raises(SystemExit):
        run.parse_args(["search"])  # search needs --model
