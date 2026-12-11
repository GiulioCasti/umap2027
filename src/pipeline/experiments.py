"""The experiments of every model, without a notebook (``scripts/run.py``), as lists of runs.

A **run** is one model fitted and scored once: ``stage``, ``window``, ``model`` (``random``,
``LightGBM``, ``AttentionMoE``, ``Attention``), its ``settings``, the source left out (``without``: ``none`` or a
source) and the ``seed``. Every model runs once per seed of ``seeds.models``, the same seeds for every model.
Two lists, from the ``sweeps`` section of the configuration:

- :func:`search_runs` (stage ``search``): the hyperparameter search of one family over
  ``models.<family>.space`` (a W&B parameter space), ``sweeps.search.runs[<family>]`` points, each once
  with the fixed seed ``seeds.search`` (not one of the evaluation seeds), on the validation of
  ``sweeps.search.window`` only. On W&B the points come from ``sweeps.search.method`` (bayes); without
  W&B they are drawn at random from the space (:func:`draw`).
- :func:`experiment_runs` (stage ``val`` or ``test``): the models of ``sweeps.experiments.models`` (the
  random score, LightGBM, the mixture of transformer experts ``AttentionMoE``, the transformer
  ``Attention``) with ``models.<family>.params`` (the chosen settings: after a search, copy the best point
  there), on every window of ``sweeps.experiments.windows``, with all sources and, with
  ``sweeps.experiments.ablations``, without one of those sources at a time. ``test`` only at closed
  configuration: :func:`pipeline.evaluation.run` (refit on train + validation).

Every run is scored on all the candidates of the quarter (``candidates.eval_sampler``).

:func:`execute` does one run: fit, positions, :func:`pipeline.evaluation.save_run` in
``<out>/<stage>/<window>/<run>_seed=<seed>/`` and its row in ``<out>/<stage>/summary.csv``;
:func:`load_positions` reads back the positions of every seed of a run. A list runs as a
Weights & Biases sweep (:func:`search_sweep`, :func:`experiment_sweep`: one W&B run per run,
any number of machines on the same sweep) or locally, one after the other.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from pipeline import evaluation as V
from pipeline.models.attention import AttentionRanker
from pipeline.models.attention_moe import AttentionMoE
from pipeline.models.base import ChoiceData
from pipeline.models.baselines import RandomRanker
from pipeline.models.lgbm import LambdaRank

#: The families with settings to choose (``models.<family>.space``).
FAMILIES = ("LightGBM", "AttentionMoE", "Attention")


def references(pipeline: dict[str, Any], seed: int | None = None) -> dict[str, Callable[[], Any]]:
    """The reference model: the random score with ``seed`` (None = the first of ``seeds.models``)."""
    seed = pipeline["seeds"]["models"][0] if seed is None else seed
    return {"random": lambda: RandomRanker(seed)}


def make_model(family: str, settings: dict[str, Any], pipeline: dict[str, Any], seed: int | None = None) -> Any:
    """``random``, or LightGBM / AttentionMoE / Attention with ``models.<family>.params`` updated by ``settings`` (a
    point of the search), with ``seed`` (None = the first of ``seeds.models``)."""
    seed = pipeline["seeds"]["models"][0] if seed is None else seed
    if family == "random":
        return references(pipeline, seed)["random"]()
    params = {**pipeline["models"][family]["params"], **settings}
    if family == "LightGBM":
        return LambdaRank(seed=seed, name=family, **params)
    if family == "AttentionMoE":
        return AttentionMoE(seed=seed, name=family, **params)
    if family == "Attention":
        return AttentionRanker(seed=seed, name=family, **params)
    raise ValueError(f"unknown model family {family}")


def space(family: str, pipeline: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``models.<family>.space``, an entry with ``values`` reduced to them (an override with ``values`` of an
    entry with a distribution keeps both keys: the values win)."""
    return {
        k: {"values": list(v["values"])} if "values" in v else dict(v)
        for k, v in pipeline["models"][family]["space"].items()
    }


def draw(space: dict[str, dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """``n`` points drawn at random from a W&B parameter space (``values``, or ``distribution`` ``int_uniform``,
    ``uniform``, ``log_uniform_values`` between ``min`` and ``max``): the search without W&B."""
    rng = np.random.default_rng(seed)

    def one(spec: dict[str, Any]) -> Any:
        if "values" in spec:
            return spec["values"][int(rng.integers(len(spec["values"])))]
        lo, hi = spec["min"], spec["max"]
        if spec["distribution"] == "int_uniform":
            return int(rng.integers(lo, hi + 1))
        if spec["distribution"] == "uniform":
            return float(rng.uniform(lo, hi))
        if spec["distribution"] == "log_uniform_values":
            return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        raise ValueError(f"draw: unknown distribution {spec['distribution']}")

    return [{k: one(v) for k, v in space.items()} for _ in range(n)]


def run_name(family: str, settings: dict[str, Any]) -> str:
    """``<family> key=value ...``, e.g. ``LightGBM n_estimators=500 num_leaves=15``."""
    return " ".join([family, *(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in settings.items())])


# ---------------------------------------------------------------- the lists of runs


def _run(
    stage: str, window: str, model: str, settings: dict[str, Any] | None = None, without: str = "none", *, seed: int
) -> dict:
    return {
        "stage": stage,
        "window": window,
        "model": model,
        "settings": settings or {},
        "without": without,
        "seed": seed,
    }


def name(run: dict[str, Any]) -> str:
    """The run's name, without the seed: ``random``, ``AttentionMoE``, ``AttentionMoE without org``, ``LightGBM
    n_estimators=500 num_leaves=15``."""
    base = run_name(run["model"], run["settings"]) if run["stage"] == "search" else run["model"]
    return base if run["without"] == "none" else f"{base} without {run['without']}"


def folder(model: str, seed: int | str) -> str:
    """The results folder of a run: its :func:`name` and seed, ``_`` for the spaces (``LightGBM_without_org_seed=0``)."""
    return f"{model} seed={seed}".replace(" ", "_")


def load_positions(out: Path | str, stage: str, window: str, model: str) -> pl.DataFrame:
    """The positions of every seed of run ``model`` (its :func:`name`, as in ``summary.csv``) in
    ``<out>/<stage>/<window>/``, concatenated, with their ``seed`` column: for :func:`pipeline.evaluation.metrics`
    and :func:`pipeline.evaluation.compare`."""
    return pl.read_parquet(str(Path(out) / stage / window / folder(model, "*") / "positions.parquet"))


def search_runs(pipeline: dict[str, Any], family: str) -> list[dict[str, Any]]:
    """``sweeps.search.runs[family]`` points drawn from ``models.<family>.space`` (:func:`draw`, seed
    ``seeds.search``) on the validation of ``sweeps.search.window``, each with the seed ``seeds.search``: the
    search without W&B."""
    opts, seed = pipeline["sweeps"]["search"], pipeline["seeds"]["search"]
    points = draw(space(family, pipeline), opts["runs"][family], seed)
    return [_run("search", opts["window"], family, s, seed=seed) for s in points]


def experiment_runs(pipeline: dict[str, Any], stage: str = "val") -> list[dict[str, Any]]:
    """The models of ``sweeps.experiments.models`` (``random`` and families of :data:`FAMILIES`) with their
    ``params`` on every window of ``sweeps.experiments``, the families also without each source of
    ``ablations``. Every run once per seed of ``seeds.models``, seed by seed: the first seed gives every
    model first."""
    opts = pipeline["sweeps"]["experiments"]
    unknown = set(opts["models"]) - {"random", *FAMILIES}
    if unknown:
        raise ValueError(f"sweeps.experiments.models: unknown {sorted(unknown)}")
    unknown = set(opts["ablations"]) - set(pipeline["sources"])
    if unknown:
        raise ValueError(f"sweeps.experiments.ablations: unknown sources {sorted(unknown)}")
    left_out = ["none", *opts["ablations"]]
    return [
        _run(stage, w, m, without=x, seed=k)
        for k in pipeline["seeds"]["models"]
        for w in opts["windows"]
        for m in opts["models"]
        for x in (["none"] if m == "random" else left_out)
    ]


# ---------------------------------------------------------------- one run


def _row(run: dict[str, Any], pos: pl.DataFrame, pipeline: dict[str, Any], **extra: Any) -> dict[str, Any]:
    m = {r["metric"]: r for r in V.metrics(pos, pipeline).iter_rows(named=True)}
    return {
        "window": run["window"],
        "model": name(run),
        "seed": run["seed"],
        "events": pos["event_id"].n_unique(),
        "chosen_rounds": pos.height,
        **{f"{k} {q}": m[k][q] for k in V.METRICS for q in ("mean", "se")},
        "settings": json.dumps(run["settings"]),
        **extra,
    }


def _write_summary(rows: list[dict[str, Any]], path: Path) -> None:
    """Add ``rows`` to ``path``, replacing the rows already there with the same window, model, seed and
    evaluation."""
    new = pl.DataFrame(rows)
    keys = [k for k in ("window", "model", "seed", "evaluation") if k in new.columns]
    if path.exists():
        old = pl.read_csv(path, infer_schema_length=None)
        if set(old.columns) == set(new.columns):
            kept = old.join(new.select(keys).cast({k: old.schema[k] for k in keys}), on=keys, how="anti")
            new = pl.concat([kept.select(new.columns).cast(new.schema, strict=False), new])
    path.parent.mkdir(parents=True, exist_ok=True)
    new.write_csv(path)


def execute(
    run: dict[str, Any],
    data: dict[tuple[str, str], ChoiceData],
    pipeline: dict[str, Any],
    out: Path | str = "results",
    log: Callable[..., None] | None = None,
) -> list[dict[str, Any]]:
    """Fit and score one run, save its positions (with a ``seed`` column) and its summary row; ``log(pos, model,
    data, extra)`` (a W&B run) receives the result, with the candidates it was scored on (``evaluation``). Every
    stage, the search too, is scored on the candidates of ``candidates.eval_sampler`` (all of them). Returns the
    summary rows."""
    stage, window, seed = run["stage"], run["window"], run["seed"]
    model = make_model(run["model"], run["settings"], pipeline, seed)
    active = tuple(s for s in pipeline["sources"] if s != run["without"])
    start = time.time()
    if stage == "test":
        pos = V.run(model, data, window, active)
    else:
        pos = V.validate(model, data, window, active)
    pos = pos.with_columns(pl.lit(seed).alias("seed"))
    extra = {"seconds": time.time() - start}
    V.save_run(
        folder(name(run), seed), pos, pipeline, root=Path(out) / stage / window, stage=stage, model=name(run),
        window=window, settings=run["settings"], active_sources=list(active), seed=seed,
    )  # fmt: skip
    n = pipeline["candidates"]["eval_sampler"]["n_candidates"]
    extra["evaluation"] = "all candidates" if n is None else f"{n} candidates"
    rows = [_row(run, pos, pipeline, evaluation=extra["evaluation"])]
    scored = data[(window, "test" if stage == "test" else "val")]
    _write_summary(rows, Path(out) / stage / "summary.csv")
    if log:
        log(pos, model, scored, extra)
    print(
        f"{stage} {window} {name(run)} seed {seed}: NDCG@10 {rows[0]['NDCG@10 mean']:.4f} ({extra['seconds']:.0f} s)",
        flush=True,
    )
    return rows


def best(out: Path | str, family: str, stage: str = "search") -> dict[str, Any]:
    """The settings of ``family`` with the highest NDCG@10, averaged over the seeds, in ``<out>/<stage>/summary.csv``
    (to copy into ``models.<family>.params``)."""
    s = pl.read_csv(Path(out) / stage / "summary.csv", infer_schema_length=None)
    top = (
        s.filter(pl.col("model").str.starts_with(family + " "))
        .group_by("settings", maintain_order=True)
        .agg(pl.col("NDCG@10 mean").mean())
        .sort("NDCG@10 mean", descending=True)
        .row(0, named=True)
    )
    return json.loads(top["settings"])


# ---------------------------------------------------------------- W&B sweeps


def config_hash(pipeline: dict[str, Any]) -> str:
    """A short hash of the whole configuration: every agent of a sweep must run the same one."""
    return hashlib.sha256(json.dumps(pipeline, sort_keys=True, default=str).encode()).hexdigest()[:12]


def run_id(run: dict[str, Any]) -> str:
    """``stage|window|model|without|seed``: the value a sweep hands to an agent (experiments)."""
    return "|".join([run["stage"], run["window"], run["model"], run["without"], str(run["seed"])])


def search_sweep(pipeline: dict[str, Any], family: str, variant: str) -> dict[str, Any]:
    """The W&B sweep of the hyperparameter search of ``family``: the space ``models.<family>.space``, method
    ``sweeps.search.method``, at most ``sweeps.search.runs[family]`` runs over every agent, NDCG@10 on the
    validation to maximise; every run with the seed ``seeds.search`` (not a parameter: a Bayesian search would
    tune it)."""
    opts = pipeline["sweeps"]["search"]
    return {
        "name": f"{variant} search {family} {opts['window']}",
        "method": opts["method"],
        "metric": {"name": "NDCG@10 mean", "goal": "maximize"},
        "run_cap": opts["runs"][family],
        "parameters": {
            "kind": {"value": "search"},
            "model": {"value": family},
            "window": {"value": opts["window"]},
            "config_hash": {"value": config_hash(pipeline)},
            **space(family, pipeline),
        },
    }


def experiment_sweep(pipeline: dict[str, Any], stage: str, variant: str) -> dict[str, Any]:
    """The W&B sweep of the experiments: a grid over the runs of :func:`experiment_runs` (one per seed)."""
    return {
        "name": f"{variant} experiments {stage}",
        "method": "grid",
        "metric": {"name": "NDCG@10 mean", "goal": "maximize"},
        "parameters": {
            "kind": {"value": "experiments"},
            "config_hash": {"value": config_hash(pipeline)},
            "run": {"values": [run_id(r) for r in experiment_runs(pipeline, stage)]},
        },
    }


def run_from_sweep(config: dict[str, Any], pipeline: dict[str, Any]) -> dict[str, Any]:
    """The run a sweep handed to this agent (its ``config``).

    :raises ValueError: If the sweep was made with another configuration than this machine's.
    """
    if config["config_hash"] != config_hash(pipeline):
        raise ValueError("this sweep was created with another configuration: same code and config.yaml needed")
    if config["kind"] == "search":
        settings = {k: config[k] for k in pipeline["models"][config["model"]]["space"]}
        return _run("search", config["window"], config["model"], settings, seed=pipeline["seeds"]["search"])
    stage, window, model, without, seed = config["run"].split("|")
    return _run(stage, window, model, without=without, seed=int(seed))
