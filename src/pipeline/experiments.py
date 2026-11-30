"""The experiments of every model, without a notebook (for the server: ``scripts/run_experiments.py``).

Three stages, all on the common 500 candidates per event:

- :func:`run_validation`: on each window's validation set, the reference models (random, naive
  Bayes of each source and of all), the grid of LightGBM (trees x leaves) and of the MoE
  (``l2_theta``). The best settings of each family are those with the highest validation MRR of
  the first window (W1), as in ``02_modelli``; they are written to ``best.yaml``.
- :func:`run_ablations`: LightGBM and the MoE with the best settings, without one source at a
  time (``active_sources``), on the validation sets.
- :func:`run_test`: only at closed configuration. :func:`pipeline.evaluation.run` (leakage checks,
  refit on train + validation, test positions) of every model with the best settings, and the
  same fitted models on all the candidates of the quarter (``eval_sampler.n_negatives: null``),
  to check that sampling does not change the order of the models.

Every run is saved with :func:`pipeline.evaluation.save_run` (positions and configuration) and each
stage writes ``summary_<stage>.csv``. ``models`` (groups of :data:`MODEL_GROUPS`) runs only some
models: their rows replace the old ones in the summaries, the others stay, and ``best.yaml`` keeps
the settings of the families not run. The common tables come from :func:`pipeline.store.load_common` (built from the raw files the
first time, then read from ``data/processed/``).
"""

from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import Any, Callable

import polars as pl
import yaml

from pipeline import evaluation as V
from pipeline.config import apply_override
from pipeline.models.base import ChoiceData
from pipeline.models.baselines import NaiveBayes, RandomRanker
from pipeline.models.lgbm import LambdaRank
from pipeline.models.moe import MoE

DEFAULT_GRIDS: dict[str, Any] = {
    "lgbm_trees": (50, 100, 200, 500, 1000), "lgbm_leaves": (15, 31, 63), "lgbm_min_data_in_leaf": 50,
    "moe_l2_theta": (0.1, 1.0, 10.0),
}
ALL = ("person", "org", "network", "market")
#: What ``models`` can name: the random score, every naive Bayes, the two model families.
MODEL_GROUPS = ("random", "NB", "LightGBM", "MoE")


def _group(name: str) -> str:
    """The group of a model name: ``random``, ``NB``, ``LightGBM`` or ``MoE``."""
    return next(g for g in MODEL_GROUPS if name == g or name.startswith(g + " "))


def _check_models(models: tuple[str, ...]) -> None:
    unknown = set(models) - set(MODEL_GROUPS)
    if unknown:
        raise ValueError(f"unknown models {sorted(unknown)}: choose among {MODEL_GROUPS}")


def references() -> dict[str, Callable[[], Any]]:
    """The reference models: random, the naive Bayes of each source, of all sources (weights 0.25)."""
    return {"random": RandomRanker, **{f"NB {s}": (lambda s=s: NaiveBayes((s,))) for s in ALL},
            "NB all": lambda: NaiveBayes(ALL, name="NB all")}


def make_model(family: str, settings: dict[str, Any], grids: dict[str, Any]) -> Any:
    """LightGBM or MoE with ``settings`` (the entries of ``best.yaml``)."""
    if family == "LightGBM":
        return LambdaRank(min_data_in_leaf=grids["lgbm_min_data_in_leaf"], **settings)
    if family == "MoE":
        return MoE(**settings)
    raise ValueError(f"unknown model family {family}")


def _row(window: str, model: str, pos: pl.DataFrame, pipeline: dict[str, Any], **extra: Any) -> dict[str, Any]:
    m = {r["metric"]: r for r in V.metrics(pos, pipeline).iter_rows(named=True)}
    return {"window": window, "model": model, "events": pos.height,
            **{f"{k} {q}": m[k][q] for k in ("HR@10", "HR@100", "MRR") for q in ("mean", "se")}, **extra}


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


def _slug(name: str) -> str:
    return name.replace(" ", "_")


def _log(msg: str, start: float) -> None:
    print(f"[{time.time() - start:7.0f} s] {msg}", flush=True)


def run_validation(data: dict[tuple[str, str], ChoiceData], pipeline: dict[str, Any], grids: dict[str, Any] = DEFAULT_GRIDS,
                   windows: tuple[str, ...] = ("W1", "W2"), out: Path | str = "results",
                   models: tuple[str, ...] = MODEL_GROUPS) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Validation of the ``models`` (groups of :data:`MODEL_GROUPS`) at every grid point; ``best`` = the
    settings with the highest MRR on ``windows[0]``, merged into the ``best.yaml`` already in ``out``
    (the families not run keep their settings)."""
    _check_models(models)
    out, start, rows = Path(out), time.time(), []
    candidates = {**{n: (None, None, f) for n, f in references().items()},
                  **{f"LightGBM {t}x{l}": ("LightGBM", {"n_estimators": t, "num_leaves": l}, None)
                     for t in grids["lgbm_trees"] for l in grids["lgbm_leaves"]},
                  **{f"MoE l2_theta {g:g}": ("MoE", {"l2_theta": g}, None) for g in grids["moe_l2_theta"]}}
    candidates = {n: c for n, c in candidates.items() if _group(n) in models}
    for w in windows:
        for name, (family, settings, factory) in candidates.items():
            model = factory() if factory else make_model(family, settings, grids)
            pos = V.validate(model, data, w)
            V.save_run(f"val_{w}_{_slug(name)}", pos, pipeline, root=out, stage="val", model=name, window=w, settings=settings)
            rows.append(_row(w, name, pos, pipeline, family=family or "reference", settings=str(settings or {})))
            _log(f"val {w} {name}: MRR {rows[-1]['MRR mean']:.4f}", start)
    out.mkdir(parents=True, exist_ok=True)
    # the best over every run of the summary (also those of earlier launches with other models or grids)
    summary = _write_summary(pl.DataFrame(rows), out / "summary_val.csv", ["window", "model"])
    first = summary.filter(pl.col("window") == windows[0])
    path = out / "best.yaml"
    best = yaml.safe_load(path.read_text()) if path.exists() else {}
    for family in [f for f in ("LightGBM", "MoE") if f in models]:
        top = first.filter(pl.col("family") == family).sort("MRR mean", descending=True).row(0, named=True)
        best[family] = ast.literal_eval(top["settings"])
    path.write_text(yaml.safe_dump(best, sort_keys=False))
    return summary, best


def run_ablations(data: dict[tuple[str, str], ChoiceData], pipeline: dict[str, Any], best: dict[str, Any],
                  grids: dict[str, Any] = DEFAULT_GRIDS, windows: tuple[str, ...] = ("W1", "W2"),
                  out: Path | str = "results", models: tuple[str, ...] = MODEL_GROUPS) -> pl.DataFrame:
    """LightGBM and MoE (those in ``models``) with the ``best`` settings, with all sources and without one
    source at a time."""
    _check_models(models)
    out, start, rows = Path(out), time.time(), []
    sources = tuple(pipeline["sources"])
    for w in windows:
        for family, settings in [(f, v) for f, v in best.items() if f in models]:
            for without in ("none", *sources):
                active = tuple(s for s in sources if s != without)
                pos = V.validate(make_model(family, settings, grids), data, w, active)
                V.save_run(f"abl_{w}_{family}_without_{without}", pos, pipeline, root=out, stage="ablations",
                           model=family, window=w, settings=settings, active_sources=list(active))
                rows.append(_row(w, family, pos, pipeline, without=without))
                _log(f"ablation {w} {family} without {without}: MRR {rows[-1]['MRR mean']:.4f}", start)
    summary = pl.DataFrame(rows)
    _write_summary(summary, out / "summary_ablations.csv", ["window", "model", "without"])
    return summary


def run_test(data: dict[tuple[str, str], ChoiceData], tables: dict[str, pl.DataFrame], pipeline: dict[str, Any],
             best: dict[str, Any], grids: dict[str, Any] = DEFAULT_GRIDS, windows: tuple[str, ...] = ("W1", "W2"),
             out: Path | str = "results", models: tuple[str, ...] = MODEL_GROUPS) -> pl.DataFrame:
    """The test, at closed configuration: the ``models`` on 500 candidates and, the same fitted model, on all of them."""
    _check_models(models)
    out, start, rows = Path(out), time.time(), []
    full = apply_override(pipeline, {"candidates": {"eval_sampler": {"n_negatives": None}}})
    factories = {**references(), **{family: (lambda f=family: make_model(f, best[f], grids)) for family in best}}
    factories = {n: f for n, f in factories.items() if _group(n) in models}
    for w in windows:
        test = data[(w, "test")]
        test_full = ChoiceData(test.events, tables, full, test.histories, test.person_features)
        for name, factory in factories.items():
            model = factory()
            pos = V.run(model, data, w)
            V.save_run(f"test_{w}_{_slug(name)}", pos, pipeline, root=out, stage="test", model=name, window=w,
                       settings=best.get(name, {}))
            rows.append(_row(w, name, pos, pipeline, evaluation="500 candidates"))
            rows.append(_row(w, name, V.evaluate(model, test_full), pipeline, evaluation="all candidates"))
            _log(f"test {w} {name}: MRR {rows[-2]['MRR mean']:.4f} (500), {rows[-1]['MRR mean']:.4f} (all)", start)
    summary = pl.DataFrame(rows)
    _write_summary(summary, out / "summary_test.csv", ["window", "model", "evaluation"])
    return summary
