"""Optional Weights & Biases record of the experiments (``scripts/run.py --wandb``).

One W&B run per model run, so the variants and the runs of every machine sit in one project and
can be filtered by configuration. Each W&B run carries:

- its identity: ``variant`` (the W&B group), stage (the job type), window, model, settings, the
  machine and the git commit, and the ``--override`` items that made the variant;
- the whole configuration (``pipeline``), to filter on any setting;
- the metrics of :func:`pipeline.evaluation.metrics` with their standard errors, and the seconds;
- for the MoE, the θ of the experts and the mean gate weights by investor type.

``results/`` stays the record: the positions per event are never uploaded. The project and the
entity are ``tracking`` in the configuration; ``wandb login`` once per machine, and
``WANDB_MODE=offline`` (then ``wandb sync``) on a machine without network.
"""

from __future__ import annotations

import socket
import subprocess
from typing import Any

import polars as pl

from pipeline.config import PROJECT_ROOT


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


class WandbTracker:
    """Send each model run to W&B (``mode``: None = W&B's default, ``"offline"``, ``"disabled"`` for tests)."""

    def __init__(
        self, pipeline: dict[str, Any], variant: str, overrides: list[str] | None = None, mode: str | None = None
    ):
        import wandb  # optional dependency: uv sync --group tracking

        self.wandb, self.variant, self.mode = wandb, variant, mode
        self.project, self.entity = pipeline["tracking"]["project"], pipeline["tracking"]["entity"]
        self.common = {
            "variant": variant,
            "host": socket.gethostname(),
            "commit": _commit(),
            "overrides": list(overrides or []),
        }

    def log_run(
        self,
        stage: str,
        window: str,
        model: str,
        settings: dict[str, Any] | None,
        metrics: dict[str, float],
        pipeline: dict[str, Any],
        tables: dict[str, pl.DataFrame] | None = None,
    ) -> None:
        """One W&B run: identity and configuration, ``metrics`` (also as summary), ``tables`` as W&B tables."""
        family = model.split()[0]
        (PROJECT_ROOT / "log").mkdir(exist_ok=True)
        run = self.wandb.init(
            project=self.project,
            entity=self.entity,
            mode=self.mode,
            dir=PROJECT_ROOT / "log",
            group=self.variant,
            job_type=stage,
            name=f"{self.variant} {stage} {window} {model}",
            tags=[self.variant, stage, window, family, self.common["host"]],
            config={
                "stage": stage,
                "window": window,
                "model": model,
                "family": family,
                "settings": settings or {},
                **self.common,
                "pipeline": pipeline,
            },
        )
        run.log({**metrics, **{n: self.wandb.Table(dataframe=t.to_pandas()) for n, t in (tables or {}).items()}})
        run.summary.update(metrics)
        run.finish()
