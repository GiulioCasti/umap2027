"""The experiments of every model, without a notebook (``scripts/run.py``), as lists of runs.

A **run** is one model fitted and scored once: ``stage``, ``window``, ``model`` (``random``,
``LightGBM``, ``MoE``, ``AttentionMoE``, ``Attention``), its ``settings``, the source left out (``without``: ``none`` or a
source) and the ``seed``. Every model runs once per seed of ``seeds.models``, the same seeds for every model.
Two lists, from the ``sweeps`` section of the configuration:

- :func:`search_runs` (stage ``search``): the hyperparameter search of one family, every
  combination of ``models.<family>.grid``, on the validation of ``sweeps.search.window`` only.
- :func:`experiment_runs` (stage ``val`` or ``test``): the models of ``sweeps.experiments.models`` (the
  random score, LightGBM, the MoE, the MoE with transformer experts ``AttentionMoE``, the transformer
  ``Attention``) with ``models.<family>.params`` (the chosen settings: after a search, copy the best point
  there), on every window of ``sweeps.experiments.windows``, with all sources and, with
  ``sweeps.experiments.ablations``, without one of those sources at a time. ``test`` only at closed
  configuration: :func:`pipeline.evaluation.run` (refit on train + validation) and the same
  fitted model on all the candidates of the quarter, to check that sampling does not change
  the order of the models.

:func:`execute` does one run: fit, positions, :func:`pipeline.evaluation.save_run` in
``<out>/<stage>/<window>/<run>_seed=<seed>/`` and its row in ``<out>/<stage>/summary.csv``;
:func:`load_positions` reads back the positions of every seed of a run. A list runs as a
Weights & Biases sweep (:func:`search_sweep`, :func:`experiment_sweep`: one W&B run per run,
any number of machines on the same sweep) or locally, one after the other.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl

from pipeline import evaluation as V
from pipeline.models.attention import AttentionRanker
from pipeline.models.attention_moe import AttentionMoE
from pipeline.models.base import ChoiceData
from pipeline.models.baselines import RandomRanker
from pipeline.models.lgbm import LambdaRank
from pipeline.models.moe import MoE

#: The families with settings to choose (``models.<family>.grid``).
FAMILIES = ("LightGBM", "MoE", "AttentionMoE", "Attention")
STAGES = ("search", "val", "test")


def references(pipeline: dict[str, Any], seed: int | None = None) -> dict[str, Callable[[], Any]]:
    """The reference model: the random score with ``seed`` (None = the first of ``seeds.models``)."""
    seed = pipeline["seeds"]["models"][0] if seed is None else seed
    return {"random": lambda: RandomRanker(seed)}


def make_model(family: str, settings: dict[str, Any], pipeline: dict[str, Any], seed: int | None = None) -> Any:
    """``random``, or LightGBM / MoE / AttentionMoE / Attention with ``models.<family>.params`` updated by
    ``settings`` (a grid point); all but the MoE (deterministic) get ``seed`` (None = the first of
    ``seeds.models``)."""
    seed = pipeline["seeds"]["models"][0] if seed is None else seed
    if family == "random":
        return references(pipeline, seed)["random"]()
    params = {**pipeline["models"][family]["params"], **settings}
    if family == "LightGBM":
        return LambdaRank(seed=seed, name=family, **params)
    if family == "MoE":
        return MoE(name=family, **params)
    if family == "AttentionMoE":
        return AttentionMoE(seed=seed, name=family, **params)
    if family == "Attention":
        return AttentionRanker(seed=seed, name=family, **params)
    raise ValueError(f"unknown model family {family}")


def grid(family: str, pipeline: dict[str, Any]) -> list[dict[str, Any]]:
    """Every combination of ``models.<family>.grid``."""
    g = pipeline["models"][family]["grid"]
    return [dict(zip(g, values, strict=True)) for values in itertools.product(*g.values())]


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
    """The run's name, without the seed: ``random``, ``MoE``, ``MoE without org``, ``LightGBM n_estimators=500
    num_leaves=15``."""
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
    """Every point of ``models.<family>.grid`` on the validation of ``sweeps.search.window``, once per seed."""
    window = pipeline["sweeps"]["search"]["window"]
    return [
        _run("search", window, family, s, seed=k) for k in pipeline["seeds"]["models"] for s in grid(family, pipeline)
    ]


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
    tables: dict[str, pl.DataFrame],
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
    n = pipeline["candidates"]["eval_sampler"]["n_negatives"]
    extra["evaluation"] = "all candidates" if n is None else f"{n} negatives"
    rows = [_row(run, pos, pipeline, evaluation=extra["evaluation"])]
    scored = data[(window, "test" if stage == "test" else "val")]
    _write_summary(rows, Path(out) / stage / "summary.csv")
    if log:
        log(pos, model, scored, extra)
    print(
        f"{stage} {window} {name(run)} seed {seed}: MRR {rows[0]['MRR mean']:.4f} ({extra['seconds']:.0f} s)",
        flush=True,
    )
    return rows


def best(out: Path | str, family: str, stage: str = "search") -> dict[str, Any]:
    """The settings of ``family`` with the highest MRR, averaged over the seeds, in ``<out>/<stage>/summary.csv``
    (to copy into ``models.<family>.params``)."""
    s = pl.read_csv(Path(out) / stage / "summary.csv", infer_schema_length=None)
    top = (
        s.filter(pl.col("model").str.starts_with(family + " "))
        .group_by("settings", maintain_order=True)
        .agg(pl.col("MRR mean").mean())
        .sort("MRR mean", descending=True)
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
    """The W&B sweep of the hyperparameter search of ``family``: one parameter per entry of
    ``models.<family>.grid`` and the seed (``seeds.models``; with method ``grid``, every point once per seed),
    method ``sweeps.search.method``, MRR on the validation to maximise."""
    opts = pipeline["sweeps"]["search"]
    return {
        "name": f"{variant} search {family} {opts['window']}",
        "method": opts["method"],
        "metric": {"name": "MRR mean", "goal": "maximize"},
        "parameters": {
            "kind": {"value": "search"},
            "model": {"value": family},
            "window": {"value": opts["window"]},
            "config_hash": {"value": config_hash(pipeline)},
            "seed": {"values": list(pipeline["seeds"]["models"])},
            **{k: {"values": list(v)} for k, v in pipeline["models"][family]["grid"].items()},
        },
    }


def experiment_sweep(pipeline: dict[str, Any], stage: str, variant: str) -> dict[str, Any]:
    """The W&B sweep of the experiments: a grid over the runs of :func:`experiment_runs` (one per seed)."""
    return {
        "name": f"{variant} experiments {stage}",
        "method": "grid",
        "metric": {"name": "MRR mean", "goal": "maximize"},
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
        settings = {k: config[k] for k in pipeline["models"][config["model"]]["grid"]}
        return _run("search", config["window"], config["model"], settings, seed=config["seed"])
    stage, window, model, without, seed = config["run"].split("|")
    return _run(stage, window, model, without=without, seed=int(seed))
