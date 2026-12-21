"""Weights & Biases record of the experiments: every model run of ``scripts/run.py`` (the runs of its
sweeps) becomes a W&B run (``--no-wandb`` to switch it off), one per seed.

The variants and the runs of every machine sit in one project, filterable by configuration.
Each W&B run carries:

- its identity: ``variant`` (the W&B group), stage (the job type), window, model, settings, seed, the
  machine, the git commit and the ``--override`` items that made the variant;
- the whole configuration (``pipeline``), to filter on any setting;
- the metrics of :func:`pipeline.evaluation.metrics` with their standard errors, and the seconds;
- for the AttentionMoE, the mean gate weights by investor type.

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


def metrics(pos: pl.DataFrame, pipeline: dict[str, Any]) -> dict[str, float]:
    """``events``, ``chosen_rounds`` and ``<metric> mean`` / ``<metric> se`` of the positions ``pos``."""
    out = {"events": pos["event_id"].n_unique(), "chosen_rounds": pos.height}
    for r in V.metrics(pos, pipeline).iter_rows(named=True):
        out |= {f"{r['metric']} mean": r["mean"], f"{r['metric']} se": r["se"]}
    return out


def gate_tables(model: Any, data: ChoiceData) -> dict[str, pl.DataFrame]:
    """For a model with a gate (the AttentionMoE): its mean gate weights by investor type on ``data`` (empty for
    other models); the weights per event and the AUC of each expert alone are in ``results/`` (:func:`.experiments.execute`)."""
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
    return {"gate_by_investor_type": gate}


class WandbTracker:
    """Complete and fill the W&B run of each model run.

    :param variant: W&B group of the runs ("main" for the base configuration).
    """

    def __init__(
        self,
        pipeline: dict[str, Any],
        variant: str = "main",
        overrides: list[str] | None = None,
    ):
        load_dotenv(PROJECT_ROOT / ".env")
        self.variant = variant
        self.project = os.getenv("project") or pipeline["tracking"]["project"]
        self.entity = os.getenv("entity") or pipeline["tracking"]["entity"]
        self.common = {
            "variant": variant,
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
        run: Any,
        seed: int,
    ) -> None:
        """Complete ``run``, the one a sweep opened for this agent, with the name, tags and configuration of model run
        ``name`` with ``seed``."""
        family = name.split()[0]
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
        tags = [self.variant, stage, window, family, self.common["host"]]
        run.name, run.tags = title, tuple(tags)
        run.config.update(config, allow_val_change=True)

    def record(
        self,
        run: Any,
        pos: pl.DataFrame,
        pipeline: dict[str, Any],
        model: Any = None,
        data: ChoiceData | None = None,
        extra: dict[str, float] | None = None,
    ) -> None:
        """Log on ``run`` the metrics of ``pos`` (also as summary) plus ``extra``, and for a ``model`` with a gate
        its tables on ``data``."""
        values = {**metrics(pos, pipeline), **(extra or {})}
        tables = gate_tables(model, data) if data is not None else {}
        run.log({**values, **{n: wandb.Table(dataframe=t.to_pandas()) for n, t in tables.items()}})
        run.summary.update(values)
