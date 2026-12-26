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
    shared = X.make_model("AttentionMoE shared gate", {}, RANDOM_PIPELINE)
    assert shared.gate == "shared" and shared.name == "AttentionMoE shared gate"
    assert X.make_model("AttentionMoE", {}, RANDOM_PIPELINE).gate == "personal"
    assert X.make_model("AttentionMoE", {"gate": "mlp"}, RANDOM_PIPELINE).gate == "mlp"


def test_the_lists_of_runs():
    def names(*args, **kwargs):
        return [X.name(r) for r in X.experiment_runs(RANDOM_PIPELINE, *args, **kwargs) if r["seed"] == 0]

    blocks = RANDOM_PIPELINE["sweeps"]["experiments"]["blocks"]
    assert names() == [*blocks["rq1"], *blocks["rq2"], *blocks["robustness"]]  # the names of the configuration
    assert names("test", ["rq1"]) == blocks["rq1"]
    assert names(families=["random", "LightGBM"]) == [n for n in names() if n.startswith(("random", "LightGBM"))]
    assert names(blocks=["robustness"], families=["AttentionMoE"]) == ["AttentionMoE split", "AttentionMoE shared gate"]
    runs = X.experiment_runs(RANDOM_PIPELINE)
    assert all(r["settings"] == {} for r in runs)  # experiments use the params
    assert [r["seed"] for r in runs] == sorted(r["seed"] for r in runs) and {r["seed"] for r in runs} == {0, 1}
    with pytest.raises(ValueError, match="rq9"):
        X.experiment_runs(RANDOM_PIPELINE, blocks=["rq9"])
    for wrong in ("Neural", "LightGBM without team"):
        p = apply_override(RANDOM_PIPELINE, {"sweeps": {"experiments": {"blocks": {"rq1": [wrong]}}}})
        with pytest.raises(ValueError, match="unknown"):
            X.experiment_runs(p)


def test_what_a_run_reads():
    assert X.active_sources("none", RANDOM_PIPELINE) == ("person", "org", "network", "market")
    assert X.active_sources("org", RANDOM_PIPELINE) == ("person", "network", "market")
    assert X.active_sources("history", RANDOM_PIPELINE) == ("market",)


def test_local_search(d, tmp_path):
    rates = {"values": [0.05 + 0.01 * k for k in range(16)]}  # enough points for three different ones
    p = apply_override(RANDOM_PIPELINE, {"models": {"LightGBM": {"space": {"learning_rate": rates}}}})
    X.local_search(p, "LightGBM", "main", d, tmp_path)
    s = pl.read_csv(tmp_path / "search" / "summary.csv")
    assert s.height == 3 and s["seed"].to_list() == [7] * 3  # sweeps.search.runs points, seed seeds.search only
    space = p["models"]["LightGBM"]["space"]
    settings = [json.loads(x) for x in s["settings"]]
    assert all(set(p) == set(space) and p["n_estimators"] in (5, 10) for p in settings)
    assert X.best(tmp_path, "LightGBM") in settings
    X.local_search(p, "LightGBM", "main", d, tmp_path / "again", count=2)
    again = pl.read_csv(tmp_path / "again" / "search" / "summary.csv")["settings"].to_list()
    assert again == s["settings"].to_list()[:2]  # the same points: seeds.search seeds the algorithm


def test_the_test_without_the_refit_trains_on_the_train_only(d, tmp_path, monkeypatch):
    runs = X.experiment_runs(RANDOM_PIPELINE, "test_train_only")
    assert [(X.name(r), r["window"], r["seed"]) for r in runs] == [("LightGBM", "W1", 0), ("LightGBM", "W1", 1)]
    fitted, fit = [], X.LambdaRank.fit
    monkeypatch.setattr(
        X.LambdaRank,
        "fit",
        lambda self, train, *a: (fitted.append(set(train.events["event_id"])), fit(self, train, *a)),
    )
    X.execute(runs[0], d, RANDOM_PIPELINE, tmp_path)
    X.execute({**runs[0], "stage": "test"}, d, RANDOM_PIPELINE, tmp_path)
    train, val = (set(d[("W1", s)].events["event_id"]) for s in ("train", "val"))
    assert fitted == [train, train | val] and val
    scored = [X.load_positions(tmp_path, s, "W1", "LightGBM") for s in ("test_train_only", "test")]  # not mixed up
    assert all(set(p["event_id"]) == set(d[("W1", "test")].events["event_id"]) for p in scored)


def test_cap_is_the_smallest_within_one_se_of_the_best(tmp_path):
    p = apply_override(RANDOM_PIPELINE, {"sweeps": {"cap": {"values": [256, 64, 128]}}})

    def write(ndcg):
        for cap, m in ndcg.items():
            rows = [
                {"window": w, "model": "AttentionMoE", "seed": 7, "NDCG@10 mean": x, "NDCG@10 se": 0.003}
                for w, x in (("W1", m), ("W2", 1.0 - m))
            ]  # W2 says the opposite: never read by the choice
            X._write_summary(rows, tmp_path / "cap" / str(cap) / "val" / "summary.csv")  # fmt: skip

    write({64: 0.0860, 128: 0.0875, 256: 0.0900})
    assert X.choose_cap(tmp_path, p) == 128  # 64 loses 0.004, 128 loses 0.0025
    write({64: 0.0880, 128: 0.0900, 256: 0.0870})
    assert X.choose_cap(tmp_path, p) == 64
    write({64: 0.0800, 128: 0.0850, 256: 0.0900})
    assert X.choose_cap(tmp_path, p) == 256


def test_cap_runs_change_only_the_histories(tmp_path):
    t = make_random_tables()
    events = E.build_events(t, RANDOM_PIPELINE)
    todo = X.cap_runs(RANDOM_PIPELINE)
    assert [(cap, X.name(r)) for cap, r in todo] == [  # the runs of the choice first
        (2, "AttentionMoE"),
        (4, "AttentionMoE"),
        (2, "AttentionMoE without network"),
        (4, "AttentionMoE without network"),
    ]
    assert all(r["stage"] == "val" and r["seed"] == RANDOM_PIPELINE["seeds"]["search"] for _, r in todo)
    for cap, r in todo:
        p = X.with_cap(RANDOM_PIPELINE, cap)
        data = V.build_choice_data(events, t, p)
        sizes = data[("W1", "val")].histories.sizes()
        assert max(sizes[f"n_{s}"].max() for s in ("person", "org", "network")) == cap
        X.execute(r, data, p, X.cap_folder(tmp_path, cap))
    s = X.cap_table(tmp_path, RANDOM_PIPELINE)
    assert s.select("window", "cap").rows() == [("W1", 2), ("W1", 4)]
    assert (s.select(pl.sum_horizontal("w_person", "w_org", "w_network")).to_series() - 1).abs().max() < 1e-5
    assert X.choose_cap(tmp_path, RANDOM_PIPELINE) in (2, 4)


def test_every_model_runs_once_per_seed():
    seeds = RANDOM_PIPELINE["seeds"]["models"]
    exp = X.experiment_runs(RANDOM_PIPELINE)
    models = {X.name(r) for r in exp}
    assert len(models) == 5 + 8 + 2 and len(exp) == len(models) * len(seeds)  # rq1, rq2, robustness
    assert sorted((X.name(r), r["seed"]) for r in exp) == sorted((m, k) for m in models for k in seeds)
    quick = apply_override(RANDOM_PIPELINE, parse_override(["seeds.models=[0]"]))
    assert len(X.experiment_runs(quick)) == len(models)


def _write_one(path, seed):
    X._write_summary([{"window": "W1", "model": "m", "seed": seed, "NDCG@10 mean": 0.1}], path)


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
    assert (tmp_path / "val" / "W1" / "LightGBM_without_history_seed=0" / "config.yaml").exists()
    s = pl.read_csv(tmp_path / "val" / "summary.csv")
    assert s["model"].to_list() == ["random", "LightGBM without history", "LightGBM"] and s["seed"].to_list() == [0] * 3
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
    X.execute(X.experiment_runs(RANDOM_PIPELINE, "test")[0], d, RANDOM_PIPELINE, tmp_path,
                     log=lambda pos, m, data, extra: extras.append(extra))  # fmt: skip
    assert "seconds" in extras[0] and (tmp_path / "test" / "W1" / "random_seed=0").exists()


def test_sweeps_hand_back_the_runs():
    exp = X.experiment_sweep(RANDOM_PIPELINE, "val", "main", X.experiment_runs(RANDOM_PIPELINE))
    assert exp["method"] == "grid" and len(exp["parameters"]["run"]["values"]) == 15 * 2  # every run, both seeds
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
        "feature_fraction": 0.8,
        "lambda_l2": 1.0,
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
    with pytest.raises(SystemExit):
        run.parse_args(["search", "--model", "LightGBM", "Attention"])  # one family at a time
    assert run.parse_args(["experiments", "--block", "rq1", "rq2"]).block == ["rq1", "rq2"]
