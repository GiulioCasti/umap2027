"""The experiments of every model, without a notebook (``scripts/run.py``).

Three stages, all on the common 500 candidates per event. The models, their fixed settings
and their grids come from the ``models`` section of the configuration, the seeds from
``seeds`` (:func:`make_model`, :func:`references`, :func:`grid`):

- :func:`run_validation`: on each window's validation set, the random score and every combination of the grid of LightGBM and of the MoE.
  The best settings of each family are those with the highest validation MRR of the first
  window (W1), as in ``02_modelli``; they are written to ``<out>/val/best.yaml``.
- :func:`run_ablations`: LightGBM and the MoE with the best settings, without one source at a
  time (``active_sources``), on the validation sets.
- :func:`run_test`: only at closed configuration. :func:`pipeline.evaluation.run` (leakage checks,
  refit on train + validation, test positions) of every model with the best settings, and the
  same fitted models on all the candidates of the quarter (``eval_sampler.n_negatives: null``),
  to check that sampling does not change the order of the models.

With a ``tracker`` (:class:`pipeline.tracking.WandbTracker`) every model run is also sent to W&B.

Outputs of a stage in ``<out>/<stage>/``: ``summary.csv`` and one folder per run,
``<window>/<run>/`` (:func:`pipeline.evaluation.save_run`: positions and configuration).
``models`` (groups of :data:`MODEL_GROUPS`) runs only some models: their rows replace the old
ones in the summaries, the others stay, and ``best.yaml`` keeps the settings of the families
not run.
"""

from __future__ import annotations

import ast
import itertools
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from pipeline import evaluation as V
from pipeline import events as E
from pipeline.config import apply_override
from pipeline.models.base import ChoiceData
from pipeline.models.baselines import RandomRanker
from pipeline.models.lgbm import LambdaRank
from pipeline.models.moe import MoE

#: The families with settings to choose (``models.<family>.grid``).
FAMILIES = ("LightGBM", "MoE")
#: What ``models`` can name: the random score and the two model families.
MODEL_GROUPS = ("random", *FAMILIES)


def _group(name: str) -> str:
    """The group of a model name: ``random``, ``LightGBM`` or ``MoE``."""
    return next(g for g in MODEL_GROUPS if name == g or name.startswith(g + " "))


def _check_models(models: tuple[str, ...]) -> None:
    unknown = set(models) - set(MODEL_GROUPS)
    if unknown:
        raise ValueError(f"unknown models {sorted(unknown)}: choose among {MODEL_GROUPS}")


def references(pipeline: dict[str, Any]) -> dict[str, Callable[[], Any]]:
    """The reference model: the random score (``seeds.models``)."""
    seed = pipeline["seeds"]["models"]
    return {"random": lambda: RandomRanker(seed)}


def make_model(family: str, settings: dict[str, Any], pipeline: dict[str, Any]) -> Any:
    """LightGBM or MoE with ``models.<family>.params`` updated by ``settings`` (a grid point, or the
    entry of ``best.yaml``); LightGBM gets ``seeds.models``."""
    params = {**pipeline["models"][family]["params"], **settings}
    if family == "LightGBM":
        return LambdaRank(seed=pipeline["seeds"]["models"], name=family, **params)
    if family == "MoE":
        return MoE(name=family, **params)
    raise ValueError(f"unknown model family {family}")


def grid(family: str, pipeline: dict[str, Any], quick: bool = False) -> list[dict[str, Any]]:
    """Every combination of ``models.<family>.grid`` (``quick``: of ``models.<family>.quick``)."""
    g = pipeline["models"][family]["quick" if quick else "grid"]
    return [dict(zip(g, values, strict=True)) for values in itertools.product(*g.values())]


def run_name(family: str, settings: dict[str, Any]) -> str:
    """``<family> key=value ...``, e.g. ``LightGBM n_estimators=500 num_leaves=15``."""
    return " ".join([family, *(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in settings.items())])


def load_best(out: Path | str) -> dict[str, Any]:
    """The settings chosen on validation, ``<out>/val/best.yaml``.

    :raises FileNotFoundError: If the validation has not been run in ``out``.
    """
    path = Path(out) / "val" / "best.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the validation first")
    return yaml.safe_load(path.read_text())


def _row(window: str, model: str, pos: pl.DataFrame, pipeline: dict[str, Any], **extra: Any) -> dict[str, Any]:
    m = {r["metric"]: r for r in V.metrics(pos, pipeline).iter_rows(named=True)}
    return {
        "window": window,
        "model": model,
        "events": pos.height,
        **{f"{k} {q}": m[k][q] for k in ("HR@10", "HR@100", "MRR") for q in ("mean", "se")},
        **extra,
    }


def _write_summary(summary: pl.DataFrame, path: Path, keys: list[str]) -> pl.DataFrame:
    """Write ``summary`` to ``path``, keeping the rows already there for other ``keys`` (a run of some
    models only does not erase the others); returns what was written."""
    if path.exists():
        old = pl.read_csv(path, infer_schema_length=None)
        if set(old.columns) == set(summary.columns):
            kept = old.join(summary.select(keys).cast({k: old.schema[k] for k in keys}), on=keys, how="anti")
            summary = pl.concat([kept.select(summary.columns).cast(summary.schema, strict=False), summary])
    path.parent.mkdir(parents=True, exist_ok=True)
    summary.write_csv(path)
    return summary


def _moe_tables(model: Any, d: ChoiceData) -> dict[str, pl.DataFrame]:
    """For a MoE: its θ and its mean gate weights by investor type on ``d`` (empty for other models)."""
    if not isinstance(model, MoE):
        return {}
    types = E.with_investor_type(d.events, d.tables["orgs"]).select("event_id", "investor_type")
    gate = (
        model.source_weights(d)
        .join(types, on="event_id")
        .group_by("investor_type")
        .agg(pl.len().alias("events"), pl.col("^w_.*$").mean())
        .sort("events", descending=True)
    )
    return {"theta": model.attribute_weights(), "gate_by_investor_type": gate}


def _metrics(row: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """The numbers of a summary row (metrics, events), for the tracker."""
    return {prefix + k: v for k, v in row.items() if k == "events" or k.endswith((" mean", " se"))}


def _slug(name: str) -> str:
    return name.replace(" ", "_")


def _log(msg: str, start: float) -> None:
    print(f"[{time.time() - start:7.0f} s] {msg}", flush=True)


def run_validation(
    data: dict[tuple[str, str], ChoiceData],
    pipeline: dict[str, Any],
    windows: tuple[str, ...] = ("W1", "W2"),
    out: Path | str = "results",
    models: tuple[str, ...] = MODEL_GROUPS,
    quick: bool = False,
    tracker: Any | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Validation of the ``models`` (groups of :data:`MODEL_GROUPS`) at every grid point; ``best`` = the
    settings with the highest MRR on ``windows[0]``, merged into the ``best.yaml`` already in
    ``<out>/val`` (the families not run keep their settings)."""
    _check_models(models)
    root, start, rows = Path(out) / "val", time.time(), []
    runs = {
        **{n: (None, None, f) for n, f in references(pipeline).items()},
        **{run_name(f, s): (f, s, None) for f in FAMILIES for s in grid(f, pipeline, quick)},
    }
    runs = {n: r for n, r in runs.items() if _group(n) in models}
    for w in windows:
        for name, (family, settings, factory) in runs.items():
            model = factory() if factory else make_model(family, settings, pipeline)
            t0 = time.time()
            pos = V.validate(model, data, w)
            seconds = time.time() - t0
            V.save_run(_slug(name), pos, pipeline, root=root / w, stage="val", model=name, window=w, settings=settings)
            rows.append(_row(w, name, pos, pipeline, family=family or "reference", settings=str(settings or {})))
            _log(f"val {w} {name}: MRR {rows[-1]['MRR mean']:.4f}", start)
            if tracker:
                metrics = {**_metrics(rows[-1]), "seconds": seconds}
                tracker.log_run("val", w, name, settings, metrics, pipeline, _moe_tables(model, data[(w, "val")]))
    # the best over every run of the summary (also those of earlier launches with other models or grids)
    summary = _write_summary(pl.DataFrame(rows), root / "summary.csv", ["window", "model"])
    first = summary.filter(pl.col("window") == windows[0])
    path = root / "best.yaml"
    best = yaml.safe_load(path.read_text()) if path.exists() else {}
    for family in [f for f in FAMILIES if f in models]:
        top = first.filter(pl.col("family") == family).sort("MRR mean", descending=True).row(0, named=True)
        best[family] = ast.literal_eval(top["settings"])
    path.write_text(yaml.safe_dump(best, sort_keys=False))
    return summary, best


def run_ablations(
    data: dict[tuple[str, str], ChoiceData],
    pipeline: dict[str, Any],
    best: dict[str, Any],
    windows: tuple[str, ...] = ("W1", "W2"),
    out: Path | str = "results",
    models: tuple[str, ...] = MODEL_GROUPS,
    tracker: Any | None = None,
) -> pl.DataFrame:
    """LightGBM and MoE (those in ``models``) with the ``best`` settings, with all sources and without one
    source at a time."""
    _check_models(models)
    root, start, rows = Path(out) / "ablations", time.time(), []
    sources = tuple(pipeline["sources"])
    for w in windows:
        for family, settings in [(f, v) for f, v in best.items() if f in models]:
            for without in ("none", *sources):
                active = tuple(s for s in sources if s != without)
                model, t0 = make_model(family, settings, pipeline), time.time()
                pos = V.validate(model, data, w, active)
                seconds = time.time() - t0
                V.save_run(
                    f"{family}_without_{without}",
                    pos,
                    pipeline,
                    root=root / w,
                    stage="ablations",
                    model=family,
                    window=w,
                    settings=settings,
                    active_sources=list(active),
                )
                rows.append(_row(w, family, pos, pipeline, without=without))
                _log(f"ablation {w} {family} without {without}: MRR {rows[-1]['MRR mean']:.4f}", start)
                if tracker:
                    metrics = {**_metrics(rows[-1]), "seconds": seconds}
                    tables = _moe_tables(model, data[(w, "val")])
                    tracker.log_run("ablations", w, f"{family} without {without}", settings, metrics, pipeline, tables)
    summary = pl.DataFrame(rows)
    _write_summary(summary, root / "summary.csv", ["window", "model", "without"])
    return summary


def run_test(
    data: dict[tuple[str, str], ChoiceData],
    tables: dict[str, pl.DataFrame],
    pipeline: dict[str, Any],
    best: dict[str, Any],
    windows: tuple[str, ...] = ("W1", "W2"),
    out: Path | str = "results",
    models: tuple[str, ...] = MODEL_GROUPS,
    tracker: Any | None = None,
) -> pl.DataFrame:
    """The test, at closed configuration: the ``models`` on 500 candidates and, the same fitted model, on all of them."""
    _check_models(models)
    root, start, rows = Path(out) / "test", time.time(), []
    full = apply_override(pipeline, {"candidates": {"eval_sampler": {"n_negatives": None}}})
    factories = {**references(pipeline), **{f: (lambda f=f: make_model(f, best[f], pipeline)) for f in best}}
    factories = {n: f for n, f in factories.items() if _group(n) in models}
    for w in windows:
        test = data[(w, "test")]
        test_full = ChoiceData(test.events, tables, full, test.histories, test.person_features)
        for name, factory in factories.items():
            model, t0 = factory(), time.time()
            pos = V.run(model, data, w)
            seconds = time.time() - t0
            V.save_run(
                _slug(name),
                pos,
                pipeline,
                root=root / w,
                stage="test",
                model=name,
                window=w,
                settings=best.get(name, {}),
            )
            rows.append(_row(w, name, pos, pipeline, evaluation="500 candidates"))
            rows.append(_row(w, name, V.evaluate(model, test_full), pipeline, evaluation="all candidates"))
            _log(f"test {w} {name}: MRR {rows[-2]['MRR mean']:.4f} (500), {rows[-1]['MRR mean']:.4f} (all)", start)
            if tracker:
                metrics = {**_metrics(rows[-2]), **_metrics(rows[-1], "all candidates/"), "seconds": seconds}
                tracker.log_run("test", w, name, best.get(name, {}), metrics, pipeline, _moe_tables(model, test))
    summary = pl.DataFrame(rows)
    _write_summary(summary, root / "summary.csv", ["window", "model", "evaluation"])
    return summary
