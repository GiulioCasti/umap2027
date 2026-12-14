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
    assert X.run_name("AttentionMoE", {"lr": 0.0005}) == "AttentionMoE lr=0.0005"


def test_the_lists_of_runs():
    exp = X.experiment_runs(RANDOM_PIPELINE, "val")
    names = [X.name(r) for r in exp]
    assert names[:3] == ["random", "LightGBM", "LightGBM without person"] and "AttentionMoE without market" in names
    assert "Attention" in names and not any(n.startswith("Attention without") for n in names)  # ablation_models
    assert all(r["settings"] == {} for r in exp)  # experiments use the params
    no_abl = apply_override(RANDOM_PIPELINE, {"sweeps": {"experiments": {"ablations": []}}})
    assert [(X.name(r), r["seed"]) for r in X.experiment_runs(no_abl, "test")] == [
        (m, k) for k in (0, 1) for m in ("random", "LightGBM", "AttentionMoE", "Attention", "AttentionMoE split")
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
    with pytest.raises(ValueError):
        X.experiment_runs(apply_override(no_abl, {"sweeps": {"experiments": {"ablation_models": ["Neural"]}}}))


def test_local_search(d, tmp_path):
    rates = {"values": [0.05 + 0.01 * k for k in range(16)]}  # enough points for three different ones
    p = apply_override(RANDOM_PIPELINE, {"models": {"LightGBM": {"space": {"learning_rate": rates}}}})
    X.local_search(p, "LightGBM", "main", d, tmp_path)
    s = pl.read_csv(tmp_path / "search" / "summary.csv")
    assert s.height == 3 and s["seed"].to_list() == [7] * 3  # sweeps.search.runs points, seed seeds.search only
    assert s["evaluation"].to_list() == ["9 candidates"] * 3  # scored like every run (eval_sampler)
    space = p["models"]["LightGBM"]["space"]
    settings = [json.loads(x) for x in s["settings"]]
    assert all(set(p) == set(space) and p["n_estimators"] in (5, 10) for p in settings)
    assert X.best(tmp_path, "LightGBM") in settings
    X.local_search(p, "LightGBM", "main", d, tmp_path / "again", count=2)
    again = pl.read_csv(tmp_path / "again" / "search" / "summary.csv")["settings"].to_list()
    assert again == s["settings"].to_list()[:2]  # the same points: seeds.search seeds the algorithm


def test_every_model_runs_once_per_seed():
    seeds = RANDOM_PIPELINE["seeds"]["models"]
    exp = X.experiment_runs(RANDOM_PIPELINE)
    models = {X.name(r) for r in exp}
    assert len(models) == 1 + 1 + 2 * 5 + 1 and len(exp) == len(models) * len(seeds)  # random, Attention, 2 x 5, split
    assert sorted((X.name(r), r["seed"]) for r in exp) == sorted((m, k) for m in models for k in seeds)
    quick = apply_override(RANDOM_PIPELINE, parse_override(["seeds.models=[0]"]))
    assert len(X.experiment_runs(quick)) == len(models)


def _write_one(path, seed):
    X._write_summary([{"window": "W1", "model": "m", "seed": seed, "evaluation": "all", "NDCG@10 mean": 0.1}], path)


def test_agents_writing_the_summary_together_lose_no_row(tmp_path):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    path = tmp_path / "summary.csv"
    spawn = multiprocessing.get_context("spawn")  # fork after polars' and torch's threads can hang
    with ProcessPoolExecutor(4, mp_context=spawn) as ex:
        list(ex.map(_write_one, [path] * 200, range(200)))
    assert sorted(pl.read_csv(path)["seed"]) == list(range(200))


def test_execute_saves_positions_and_summary(d, tmp_path):
    got = []
    for r in X.experiment_runs(RANDOM_PIPELINE)[:3]:
        X.execute(r, d, RANDOM_PIPELINE, tmp_path, log=lambda pos, m, data, extra: got.append((pos.height, extra)))
    assert (tmp_path / "val" / "W1" / "LightGBM_without_person_seed=0" / "config.yaml").exists()
    s = pl.read_csv(tmp_path / "val" / "summary.csv")
    assert s["model"].to_list() == ["random", "LightGBM", "LightGBM without person"] and s["seed"].to_list() == [0] * 3
    assert all(n == d[("W1", "val")].events["choices"].list.len().sum() and "seconds" in e for n, e in got)
    X.execute(X.experiment_runs(RANDOM_PIPELINE)[0], d, RANDOM_PIPELINE, tmp_path)  # rerun: replaced, not doubled
    assert pl.read_csv(tmp_path / "val" / "summary.csv").height == 3
    second = next(r for r in X.experiment_runs(RANDOM_PIPELINE) if r["model"] == "random" and r["seed"] == 1)
    X.execute(second, d, RANDOM_PIPELINE, tmp_path)  # another seed: a row of its own
    assert pl.read_csv(tmp_path / "val" / "summary.csv").height == 4
    path = tmp_path / "val" / "summary.csv"  # rows written with fewer columns (an older metric list) are kept
    pl.read_csv(path).drop("NDCG@50 mean").write_csv(path)
    X.execute(second, d, RANDOM_PIPELINE, tmp_path)
    s = pl.read_csv(path)
    assert s.height == 4 and s["NDCG@50 mean"].null_count() == 3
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
    assert exp["method"] == "grid" and len(exp["parameters"]["run"]["values"]) == 13 * 2  # every run, both seeds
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
