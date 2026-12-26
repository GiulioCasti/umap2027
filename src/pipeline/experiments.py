"""The experiments of every model, without a notebook (``scripts/run.py``), as lists of runs.

A **run** is one model fitted and scored once: ``stage``, ``window``, ``model`` (``random``,
``LightGBM``, ``AttentionMoE``, ``Attention``), its ``settings``, what is left out (``without``: ``none``, a
source or ``history``, every source with one) and the ``seed``. Every model runs once per seed of ``seeds.models``, the same seeds for every model.
From the ``sweeps`` section of the configuration:

- the hyperparameter search of one family (stage ``search``, :func:`search_sweep`) over
  ``models.<family>.space`` (a W&B parameter space), ``sweeps.search.runs[<family>]`` points proposed by
  W&B's ``sweeps.search.method`` (bayes), each once with the fixed seed ``seeds.search`` (not one of the
  evaluation seeds), on the validation of ``sweeps.search.window`` only. The points depend on the results
  before them, so the search is not a list: on the W&B server, or on this machine with the same algorithm
  and nothing logged online (:func:`local_search`).
- :func:`experiment_runs` (stage ``val`` or ``test``): the runs of ``sweeps.experiments.blocks``, one block per
  research question, with ``models.<family>.params`` (the chosen settings: after a search, copy the best point
  there), on every window of ``sweeps.experiments.windows``. ``test`` only at closed
  configuration: :func:`pipeline.evaluation.run` (refit on train + validation). ``test_train_only``: the runs of
  ``sweeps.experiments.train_only`` on the test without that refit: a robustness check.

- :func:`cap_runs`: the choice of ``features.history.max_len``, how many rounds of each history are read (stage
  ``val``, folder ``<out>/cap/<cap>/``). It changes what every model reads, so it is not in the search of each
  family: one value for every source, model and window, chosen by :func:`choose_cap`.

Every run is scored on all the candidates of the quarter.

:func:`execute` does one run: fit, positions, :func:`pipeline.evaluation.save_run` in
``<out>/<stage>/<window>/<run>_seed=<seed>/`` and its row in ``<out>/<stage>/summary.csv``;
:func:`load_positions` reads back the positions of every seed of a run. A list runs as a
Weights & Biases sweep (:func:`search_sweep`, :func:`experiment_sweep`: one W&B run per run,
any number of machines on the same sweep) or locally, one after the other (:func:`local_search`).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from pipeline import evaluation as V
from pipeline.config import apply_override
from pipeline.models.attention import AttentionRanker
from pipeline.models.attention_moe import AttentionMoE
from pipeline.models.base import ChoiceData, SourceWeighted
from pipeline.models.baselines import RandomRanker
from pipeline.models.lgbm import LambdaRank
from pipeline.models.split import SplitByAngel

#: The families with settings to choose (``models.<family>.space``).
FAMILIES = ("LightGBM", "AttentionMoE", "Attention")
#: ``<family> split``: one copy of the family for the angels, one for the others (:class:`.models.split.SplitByAngel`).
SPLIT = " split"
#: ``AttentionMoE shared gate``: the same weights of the gate for every person (``gate: shared``).
SHARED_GATE = " shared gate"
#: ``<model> without <what>`` in the name of a run; ``history``: without every source with a history.
WITHOUT, HISTORY = " without ", "history"
#: The stages of the experiments: the validation, the test, the test without the refit on the validation year.
STAGES = ("val", "test", "test_train_only")


def make_model(family: str, settings: dict[str, Any], pipeline: dict[str, Any], seed: int | None = None) -> Any:
    """``random``, or LightGBM / AttentionMoE / Attention with ``models.<family>.params`` updated by ``settings`` (a
    point of the search), with ``seed`` (None = the first of ``seeds.models``); ``<family> split`` the same family
    split by angel (:class:`.models.split.SplitByAngel`, a robustness check for the appendix); ``AttentionMoE shared
    gate`` with ``gate: shared``."""
    seed = pipeline["seeds"]["models"][0] if seed is None else seed
    if family == "AttentionMoE" + SHARED_GATE:
        model = make_model("AttentionMoE", {**settings, "gate": "shared"}, pipeline, seed)
        model.name = family
        return model
    if family.endswith(SPLIT):
        base = family.removesuffix(SPLIT)
        return SplitByAngel(lambda: make_model(base, settings, pipeline, seed), name=family)
    if family == "random":
        return RandomRanker(seed)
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
    return base if run["without"] == "none" else f"{base}{WITHOUT}{run['without']}"


def active_sources(without: str, pipeline: dict[str, Any]) -> tuple[str, ...]:
    """The sources a run reads: all but ``without`` (``none``, a source, or ``history``: only the market left)."""
    if without == HISTORY:
        return ("market",)
    return tuple(s for s in pipeline["sources"] if s != without)


def folder(model: str, seed: int | str) -> str:
    """The results folder of a run: its :func:`name` and seed, ``_`` for the spaces (``LightGBM_without_org_seed=0``)."""
    return f"{model} seed={seed}".replace(" ", "_")


def load_positions(out: Path | str, stage: str, window: str, model: str) -> pl.DataFrame:
    """The positions of every seed of run ``model`` (its :func:`name`, as in ``summary.csv``) in
    ``<out>/<stage>/<window>/``, concatenated, with their ``seed`` column: for :func:`pipeline.evaluation.metrics`
    and :func:`pipeline.evaluation.compare`."""
    return pl.read_parquet(str(Path(out) / stage / window / folder(model, "*") / "positions.parquet"))


def experiment_runs(
    pipeline: dict[str, Any],
    stage: str = "val",
    blocks: list[str] | None = None,
    families: list[str] | None = None,
) -> list[dict[str, Any]]:
    """The runs of the ``blocks`` of ``sweeps.experiments.blocks`` (default: all) on every window, only those of the
    models in ``families`` (default: all; ``AttentionMoE`` includes its split and its shared gate); at stage ``test_train_only`` the runs
    of ``sweeps.experiments.train_only`` instead. Every run once per seed of ``seeds.models``, seed by seed.

    :raises ValueError: If a block, a model or what a run leaves out is unknown.
    """
    opts = pipeline["sweeps"]["experiments"]
    unknown = set(blocks or []) - set(opts["blocks"])
    if unknown:
        raise ValueError(f"sweeps.experiments.blocks: no {sorted(unknown)}")
    if stage == "test_train_only":
        names = opts["train_only"]
    else:
        names = list(dict.fromkeys(n for b in blocks or opts["blocks"] for n in opts["blocks"][b]))
    parts = []
    for n in names:
        model, _, without = n.partition(WITHOUT)
        if model not in ("random", *FAMILIES, *(f + SPLIT for f in FAMILIES), "AttentionMoE" + SHARED_GATE):
            raise ValueError(f"sweeps.experiments: unknown model in {n!r}")
        if without not in ("", HISTORY, *pipeline["sources"]):
            raise ValueError(f"sweeps.experiments: unknown source in {n!r}")
        if families is None or model.removesuffix(SPLIT).removesuffix(SHARED_GATE) in families:
            parts.append((model, without or "none"))
    return [
        _run(stage, w, m, without=x, seed=k)
        for k in pipeline["seeds"]["models"]
        for w in opts["windows"]
        for m, x in parts
    ]


# ---------------------------------------------------------------- the cap of the histories


def with_cap(pipeline: dict[str, Any], cap: int) -> dict[str, Any]:
    """``pipeline`` with at most the ``cap`` most recent rounds of every source with a history."""
    max_len = dict.fromkeys(pipeline["features"]["history"]["max_len"], cap)
    return apply_override(pipeline, {"features": {"history": {"max_len": max_len}}})


def cap_runs(pipeline: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    """(cap, run) for every cap of ``sweeps.cap.values``: the model with its ``params`` on every window of
    ``sweeps.cap.windows``, with all sources and without ``sweeps.cap.ablation``, on the validation, with the seed
    ``seeds.search``. The runs :func:`choose_cap` reads come first."""
    opts = pipeline["sweeps"]["cap"]
    windows = [opts["window"], *(w for w in opts["windows"] if w != opts["window"])]
    return [
        (cap, _run("val", w, opts["model"], without=x, seed=pipeline["seeds"]["search"]))
        for w in windows
        for x in ("none", opts["ablation"])
        for cap in sorted(opts["values"])
    ]


def cap_folder(out: Path | str, cap: int) -> Path:
    """The results folder of the runs with ``cap``."""
    return Path(out) / "cap" / str(cap)


def choose_cap(out: Path | str, pipeline: dict[str, Any]) -> int:
    """The smallest cap of ``sweeps.cap.values`` whose NDCG@10 on the validation of ``sweeps.cap.window`` is within
    one standard error (of the best one) of the best: a longer history has to earn its cost. The other windows are
    never read: the cap is common to all, and the validation year of W2 is in the test of W1."""
    opts = pipeline["sweeps"]["cap"]
    row = (pl.col("window") == opts["window"]) & (pl.col("model") == opts["model"])
    ndcg = {}
    for cap in sorted(opts["values"]):
        s = pl.read_csv(cap_folder(out, cap) / "val" / "summary.csv", infer_schema_length=None)
        ndcg[cap] = s.filter(row).select("NDCG@10 mean", "NDCG@10 se").row(0)
    top, se = max(ndcg.values())
    return next(cap for cap, (mean, _) in ndcg.items() if mean >= top - se)


def cap_table(out: Path | str, pipeline: dict[str, Any]) -> pl.DataFrame:
    """Per window and cap, what must not change with the cap: the metrics, the mean weights of the gate and the AUC
    lost without ``sweeps.cap.ablation`` (paired, with its interval and p-value)."""
    opts = pipeline["sweeps"]["cap"]
    seed, ablation = pipeline["seeds"]["search"], opts["ablation"]
    rows = []
    for w in opts["windows"]:
        for cap in sorted(opts["values"]):
            root = cap_folder(out, cap)
            full, less = (
                load_positions(root, "val", w, m) for m in (opts["model"], f"{opts['model']} without {ablation}")
            )
            m = {r["metric"]: r["mean"] for r in V.metrics(full, pipeline).iter_rows(named=True)}
            lost = V.compare(full, less, pipeline).row(by_predicate=pl.col("metric") == "AUC", named=True)
            weights = pl.read_parquet(root / "val" / w / folder(opts["model"], seed) / "weights.parquet")
            rows.append(
                {
                    "window": w,
                    "cap": cap,
                    "NDCG@10": m["NDCG@10"],
                    "AUC": m["AUC"],
                    **weights.select(pl.col("^w_.*$").mean()).row(0, named=True),
                    f"AUC lost without {ablation}": lost["diff"],
                    **{k: lost[k] for k in ("ci_low", "ci_high", "p_value")},
                }
            )
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- one run


def _row(run: dict[str, Any], pos: pl.DataFrame, pipeline: dict[str, Any]) -> dict[str, Any]:
    m = {r["metric"]: r for r in V.metrics(pos, pipeline).iter_rows(named=True)}
    return {
        "window": run["window"],
        "model": name(run),
        "seed": run["seed"],
        "events": pos["event_id"].n_unique(),
        "chosen_rounds": pos.height,
        **{f"{k} {q}": m[k][q] for k in V.METRICS for q in ("mean", "se")},
        "settings": json.dumps(run["settings"]),
    }


def _write_summary(rows: list[dict[str, Any]], path: Path) -> None:
    """Add ``rows`` to ``path``, replacing the rows already there with the same window, model and
    seed. Under a lock: several agents on one machine (screens) may finish at the same time."""
    new = pl.DataFrame(rows)
    keys = [k for k in ("window", "model", "seed") if k in new.columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            old = pl.read_csv(path, infer_schema_length=None)
            kept = old.join(new.select(keys).cast({k: old.schema[k] for k in keys}), on=keys, how="anti")
            new = pl.concat([kept, new], how="diagonal_relaxed")  # a column only one side has: empty on the other
        new.write_csv(path)


def execute(
    run: dict[str, Any],
    data: dict[tuple[str, str], ChoiceData],
    pipeline: dict[str, Any],
    out: Path | str = "results",
    log: Callable[..., None] | None = None,
) -> list[dict[str, Any]]:
    """Fit and score one run, save its positions (with a ``seed`` column), for a model with a gate its weights per
    event (``weights.parquet``), the AUC of g and of each expert alone (``alone.parquet``) and of each expert with
    its source's histories shuffled (``placebo.parquet``), log P_s of each chosen round next to the gate's weights
    (``responsibilities.parquet``), and its summary row; ``log(pos, model,
    data, extra)`` (a W&B run) receives the result. Returns the summary rows."""
    stage, window, seed = run["stage"], run["window"], run["seed"]
    model = make_model(run["model"], run["settings"], pipeline, seed)
    active = active_sources(run["without"], pipeline)
    start = time.time()
    if stage in ("test", "test_train_only"):
        pos = V.run(model, data, window, active, refit=stage == "test")
    else:
        pos = V.validate(model, data, window, active)
    pos = pos.with_columns(pl.lit(seed).alias("seed"))
    extra = {"seconds": time.time() - start}
    path = V.save_run(
        folder(name(run), seed), pos, pipeline, root=Path(out) / stage / window, stage=stage, model=name(run),
        window=window, settings=run["settings"], active_sources=list(active), seed=seed,
    )  # fmt: skip
    scored = data[(window, "test" if stage in ("test", "test_train_only") else "val")]
    if isinstance(model, SourceWeighted):  # the gate's weights per event, for the figures and the groups
        model.source_weights(scored).with_columns(pl.lit(seed).alias("seed")).write_parquet(path / "weights.parquet")
    if hasattr(model, "alone"):  # AUC of g alone and of each expert alone, to read next to the weights
        model.alone(scored).with_columns(pl.lit(seed).alias("seed")).write_parquet(path / "alone.parquet")
    if hasattr(model, "responsibilities"):  # log P_s of each chosen round next to w_s: the posterior responsibilities
        resp = model.responsibilities(scored).with_columns(pl.lit(seed).alias("seed"))
        resp.write_parquet(path / "responsibilities.parquet")
    if hasattr(model, "placebo"):  # each expert with its source's histories shuffled: does it read the history?
        placebo = [{"source": s, **model.placebo(scored, s)} for s in model.experts]
        pl.DataFrame(placebo).with_columns(pl.lit(seed).alias("seed")).write_parquet(path / "placebo.parquet")
    rows = [_row(run, pos, pipeline)]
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


def experiment_sweep(pipeline: dict[str, Any], stage: str, variant: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """The W&B sweep of the experiments: a grid over ``runs`` (:func:`experiment_runs`, one per seed)."""
    return {
        "name": f"{variant} experiments {stage}",
        "method": "grid",
        "metric": {"name": "NDCG@10 mean", "goal": "maximize"},
        "parameters": {
            "kind": {"value": "experiments"},
            "config_hash": {"value": config_hash(pipeline)},
            "run": {"values": [run_id(r) for r in runs]},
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


def local_search(
    pipeline: dict[str, Any],
    family: str,
    variant: str,
    data: dict[tuple[str, str], ChoiceData],
    out: Path | str = "results",
    count: int | None = None,
) -> None:
    """The search of :func:`search_sweep` on this machine, without the W&B server and nothing logged online:
    W&B's own algorithm (``sweeps.next_run``, from ``wandb[sweeps]``) proposes each point from the NDCG@10 of
    the points before it; at most ``count`` of the ``run_cap`` points. Not resumable: a new call starts over."""
    import sweeps

    seed = pipeline["seeds"]["search"]
    random.seed(seed)  # sweeps draws from the global generators
    np.random.seed(seed)
    sweep, done = search_sweep(pipeline, family, variant), []
    for i in range(min(count or sweep["run_cap"], sweep["run_cap"])):
        point = sweeps.next_run(sweep, done).config
        config = {k: v["value"].item() if isinstance(v["value"], np.generic) else v["value"] for k, v in point.items()}
        ndcg = execute(run_from_sweep(config, pipeline), data, pipeline, out)[0]["NDCG@10 mean"]
        done.append(
            sweeps.SweepRun(
                name=str(i), state=sweeps.RunState.finished, config=point, summary_metrics={"NDCG@10 mean": ndcg}
            )
        )
