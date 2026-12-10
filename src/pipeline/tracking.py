"""Weights & Biases record of the experiments: every model run of ``scripts/run.py`` (the runs of its
sweeps) and of ``02_modelli`` becomes a W&B run (``--no-wandb`` / ``USE_WANDB = False`` to switch it off),
one per seed.

The variants and the runs of every machine sit in one project, filterable by configuration.
Each W&B run carries:

- its identity: ``variant`` (the W&B group), stage (the job type), window, model, settings, seed, the
  machine, the git commit, where it was launched (``cli`` or ``notebook``) and the ``--override``
  items that made the variant;
- the whole configuration (``pipeline``), to filter on any setting;
- the metrics of :func:`pipeline.evaluation.metrics` with their standard errors, and the seconds;
- for the MoE and the AttentionMoE, the mean gate weights by investor type; for the MoE also the θ of its
  experts (the AttentionMoE has none).

``results/`` stays the record: the positions per event are never uploaded. Entity and project come
from ``.env`` (``entity=``, ``project=``, as in ``.env.example``), else from ``tracking`` in the
configuration. ``wandb login`` once per machine; ``WANDB_MODE=offline`` (then ``wandb sync``) on a
machine without network.
"""

from __future__ import annotations

import os
import socket
import subprocess
from typing import Any

import polars as pl
import wandb
from dotenv import load_dotenv

from pipeline import evaluation as V
from pipeline.config import PROJECT_ROOT
from pipeline.models.base import ChoiceData, SourceWeighted


def _commit() -> str | None:
    """The git commit of the code, with ``-dirty`` if there are uncommitted changes (None outside git)."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return sha + ("-dirty" if dirty else "")


def metrics(pos: pl.DataFrame, pipeline: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """``events`` and ``<metric> mean`` / ``<metric> se`` of the positions ``pos``, names after ``prefix``."""
    out = {f"{prefix}events": pos["event_id"].n_unique(), f"{prefix}chosen_rounds": pos.height}
    for r in V.metrics(pos, pipeline).iter_rows(named=True):
        out |= {f"{prefix}{r['metric']} mean": r["mean"], f"{prefix}{r['metric']} se": r["se"]}
    return out


def moe_tables(model: Any, data: ChoiceData) -> dict[str, pl.DataFrame]:
    """For a model with a gate (MoE, AttentionMoE): its mean gate weights by investor type on ``data`` and, if it
    has them (the MoE), its θ (empty for other models)."""
    if not isinstance(model, SourceWeighted):
        return {}
    types = data.person_features.select("event_id", "investor_type")  # at the cut
    gate = (
        model.source_weights(data)
        .join(types, on="event_id")
        .group_by("investor_type")
        .agg(pl.len().alias("events"), pl.col("^w_.*$").mean())
        .sort("events", descending=True)
    )
    theta = {"theta": model.attribute_weights()} if hasattr(model, "attribute_weights") else {}
    return {**theta, "gate_by_investor_type": gate}


class WandbTracker:
    """Send each model run to W&B.

    :param variant: W&B group of the runs ("main" for the base configuration).
    :param origin: ``cli`` or ``notebook``.
    :param mode: None = W&B's default (online, or ``WANDB_MODE``), ``"offline"``, ``"disabled"`` (tests).
    """

    def __init__(
        self,
        pipeline: dict[str, Any],
        variant: str = "main",
        overrides: list[str] | None = None,
        origin: str = "cli",
        mode: str | None = None,
    ):
        load_dotenv(PROJECT_ROOT / ".env")
        self.variant, self.mode = variant, mode
        self.project = os.getenv("project") or pipeline["tracking"]["project"]
        self.entity = os.getenv("entity") or pipeline["tracking"]["entity"]
        self.common = {
            "variant": variant,
            "origin": origin,
            "host": socket.gethostname(),
            "commit": _commit(),
            "overrides": list(overrides or []),
        }

    def start(
        self,
        stage: str,
        window: str,
        name: str,
        settings: dict[str, Any] | None,
        pipeline: dict[str, Any],
        run: Any = None,
        seed: int | None = None,
    ):
        """Open the W&B run of model run ``name`` with ``seed`` (None = the first of ``seeds.models``, the default
        of :func:`pipeline.experiments.make_model`), or complete ``run`` (the one a sweep opened for this agent:
        a sweep's runs are grouped by the sweep, so only name, tags and configuration are set)."""
        family = name.split()[0]
        seed = pipeline["seeds"]["models"][0] if seed is None else seed
        config = {
            "stage": stage,
            "window": window,
            "model": name,
            "family": family,
            "settings": settings or {},
            "seed": seed,
            **self.common,
            "pipeline": pipeline,
        }
        title = f"{self.variant} {stage} {window} {name} seed={seed}"
        tags = [self.variant, stage, window, family, self.common["origin"], self.common["host"]]
        if run is not None:
            run.name, run.tags = title, tuple(tags)
            run.config.update(config, allow_val_change=True)
            return run
        (PROJECT_ROOT / "log").mkdir(exist_ok=True)
        return wandb.init(
            project=self.project,
            entity=self.entity,
            mode=self.mode,
            dir=PROJECT_ROOT / "log",
            group=self.variant,
            job_type=stage,
            name=title,
            tags=tags,
            config=config,
        )

    def record(
        self,
        run: Any,
        pos: pl.DataFrame,
        pipeline: dict[str, Any],
        model: Any = None,
        data: ChoiceData | None = None,
        extra: dict[str, float] | None = None,
    ) -> None:
        """Log on ``run`` the metrics of ``pos`` (also as summary) plus ``extra``, and for a MoE ``model`` its
        tables on ``data``."""
        values = {**metrics(pos, pipeline), **(extra or {})}
        tables = moe_tables(model, data) if data is not None else {}
        run.log({**values, **{n: wandb.Table(dataframe=t.to_pandas()) for n, t in tables.items()}})
        run.summary.update(values)

    def log_run(
        self,
        stage: str,
        window: str,
        name: str,
        settings: dict[str, Any] | None,
        pos: pl.DataFrame,
        pipeline: dict[str, Any],
        model: Any = None,
        data: ChoiceData | None = None,
        extra: dict[str, float] | None = None,
        seed: int | None = None,
    ) -> None:
        """One W&B run for the positions ``pos`` of model ``name`` with ``seed``: :meth:`start`, :meth:`record`,
        finish."""
        run = self.start(stage, window, name, settings, pipeline, seed=seed)
        self.record(run, pos, pipeline, model, data, extra)
        run.finish()
