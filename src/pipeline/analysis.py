"""The results of the paper, question by question, from the runs saved in ``results/<stage>/`` only.

:class:`Results` reads the runs of one stage; each function gives one table, for ``notebooks/02_modelli`` and
:mod:`pipeline.figures`:

- RQ1, do the histories hold signals about the next investment? :func:`metrics_table`, :func:`differences` between
  the models, :func:`experts_alone` (each expert against the popularity of the round and against its placebo).
- RQ2, how much does each source count? :func:`weights` of the gate (:func:`weight_stability`: do the seeds agree?)
  and :func:`ablations`.
- RQ3, for whom does it change? The same two within groups of people (``by``) and :func:`contrast`, the difference
  between two groups. Only the people with a fund history (:func:`with_fund`): the others have no fund to follow.

:func:`tests_table` puts the comparisons together, with their p-values corrected within each question.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from pipeline import evaluation as V
from pipeline import experiments as X

#: The sources with a weight of the gate.
GATED = ("person", "org", "network")
#: The metrics tested: the main one, and the one of the groups and of the ablations (it uses the whole ranking).
TESTED = ("NDCG@10", "AUC")
#: The model the weights come from.
GATE_MODEL = "AttentionMoE"


class Results:
    """The runs of ``<out>/<stage>/``: their positions and, for a model with a gate, what was saved next to them.

    :param event_groups: :func:`pipeline.evaluation.groups` (one row per chosen round).
    """

    def __init__(self, out: Path | str, stage: str, pipeline: dict[str, Any], event_groups: pl.DataFrame):
        self.out, self.stage, self.pipeline, self.groups = Path(out), stage, pipeline, event_groups
        self.root = self.out / stage
        path = self.root / "summary.csv"
        if not path.exists():
            raise FileNotFoundError(f"no run in {self.root}: scripts/run.py experiments --stage {stage}")
        self.summary = pl.read_csv(path, infer_schema_length=None)
        self.windows = [w for w in pipeline["windows"] if w in set(self.summary["window"])]
        self._positions: dict[tuple[str, str], pl.DataFrame] = {}

    def missing(self, blocks: list[str] | None = None) -> list[str]:
        """The runs of these blocks (default: all) not in ``summary.csv``, as ``window name seed``."""
        done = set(self.summary.select("window", "model", "seed").iter_rows())
        runs = X.experiment_runs(self.pipeline, self.stage, blocks)
        todo = [(r["window"], X.name(r), r["seed"]) for r in runs]
        return [f"{w} {m} seed {s}" for w, m, s in todo if (w, m, s) not in done]

    def positions(self, window: str, model: str) -> pl.DataFrame:
        """The positions of run ``model`` (its name in ``summary.csv``), every seed.

        :raises FileNotFoundError: If the run is not there.
        """
        key = (window, model)
        if key not in self._positions:
            if not self.summary.filter(pl.col("window") == window, pl.col("model") == model).height:
                raise FileNotFoundError(f"no run {model!r} on {window} in {self.root}")
            self._positions[key] = X.load_positions(self.out, self.stage, window, model)
        return self._positions[key]

    def saved(self, window: str, file: str, model: str = GATE_MODEL) -> pl.DataFrame:
        """``file`` (``weights``, ``alone``, ``placebo``) of run ``model``, every seed."""
        return pl.read_parquet(str(self.root / window / X.folder(model, "*") / f"{file}.parquet"))

    def events(self, window: str) -> pl.DataFrame:
        """One row per event scored in ``window``: ``event_id``, ``person_id``, the weights of the gate averaged over
        the seeds, and the groups of the person at the cut."""
        cols = ["event_id", "investor_type", "angel_at_cut", "history_band", "role_group"]
        w = self.saved(window, "weights").group_by("event_id", "person_id").agg(pl.col("^w_.*$").mean())
        return w.join(self.groups.unique("event_id").select(cols), on="event_id").sort("event_id")


def with_fund(R: Results) -> pl.DataFrame:
    """The events (``event_id``) of the people with a fund history at the cut: the ones where the gate can give the
    fund a weight (0 by construction elsewhere). A property of the event, not of the fit: the gate masks the empty
    histories."""
    return pl.concat([R.events(w).filter(pl.col("w_org") > 0).select("event_id") for w in R.windows])


def _kept(d: pl.DataFrame, only: pl.DataFrame | None) -> pl.DataFrame:
    return d if only is None else d.join(only, on="event_id", how="semi")


def _large(R: Results, d: pl.DataFrame) -> pl.DataFrame:
    """``d`` without the groups under ``evaluation.min_group_events`` events."""
    return d.filter(pl.col("events") >= R.pipeline["evaluation"]["min_group_events"])


def metrics_table(R: Results, models: list[str], by: str | None = None, only: pl.DataFrame | None = None):
    """``window``, ``model``, (``by``, ``events``, ``people``), ``metric``, ``mean``, ``se``."""
    parts = []
    for w in R.windows:
        for m in models:
            pos = _kept(R.positions(w, m), only)
            t = V.metrics_by_group(pos, R.groups, by, R.pipeline) if by else V.metrics(pos, R.pipeline)
            parts.append(t.select(pl.lit(w).alias("window"), pl.lit(m).alias("model"), pl.all()))
    d = pl.concat(parts)
    return _large(R, d) if by else d


def differences(R: Results, pairs: list[tuple[str, str]], by: str | None = None, only: pl.DataFrame | None = None):
    """Paired differences a − b for every ``(a, b)`` of ``pairs``: ``window``, ``a``, ``b``, (``by``, ``events``),
    ``metric``, ``diff``, ``ci_low``, ``ci_high``, ``p_value``."""
    parts = []
    for w in R.windows:
        for a, b in pairs:
            pa, pb = _kept(R.positions(w, a), only), _kept(R.positions(w, b), only)
            t = V.compare_by_group(pa, pb, R.groups, by, R.pipeline) if by else V.compare(pa, pb, R.pipeline)
            parts.append(t.select(pl.lit(w).alias("window"), pl.lit(a).alias("a"), pl.lit(b).alias("b"), pl.all()))
    d = pl.concat(parts)
    return _large(R, d) if by else d


def experts_alone(R: Results) -> pl.DataFrame:
    """The AUC of the popularity of the round alone (``g``), of each expert of the AttentionMoE alone with the
    histories shuffled among the events of the same quarter (``shuffled``) and with the true ones (``expert``), on
    the events where the source has a history. An expert that does not beat both reads no history."""
    parts = []
    for w in R.windows:
        alone = (
            R.saved(w, "alone").group_by("source").agg(pl.col("chosen_rounds").first(), pl.col("g", "expert").mean())
        )
        placebo = R.saved(w, "placebo").group_by("source").agg(pl.col("shuffled").mean())
        parts.append(alone.join(placebo, on="source").select(pl.lit(w).alias("window"), pl.all()))
    order = {s: i for i, s in enumerate(GATED)}
    return pl.concat(parts).sort("window", pl.col("source").replace_strict(order)).cast({pl.Float32: pl.Float64})


def ablations(R: Results, models: list[str], sources: tuple[str, ...], by: str | None = None, only=None):
    """What each model loses without each source (full − without): :func:`differences` with ``model`` and ``source``
    in place of ``a`` and ``b``."""
    d = differences(R, [(m, f"{m}{X.WITHOUT}{s}") for m in models for s in sources], by, only)
    return d.rename({"a": "model"}).with_columns(pl.col("b").str.split(X.WITHOUT).list.last().alias("source")).drop("b")


def weights(R: Results, by: list[str] | None = None, only: pl.DataFrame | None = None) -> pl.DataFrame:
    """The mean weights of the gate over the events: ``window``, the columns ``by``, ``events``, ``source``,
    ``mean``, ``se`` (bootstrap by person)."""
    rows = []
    for w in R.windows:
        ev = _kept(R.events(w), only)
        groups = ev.partition_by(by, as_dict=True, maintain_order=False) if by else {(): ev}
        for key, g in groups.items():
            for s in GATED:
                mean, se = V.bootstrap_mean(g[f"w_{s}"], g["person_id"], R.pipeline)
                rows.append({"window": w, **dict(zip(by or [], key, strict=True)), "events": g.height, "source": s,
                             "mean": mean, "se": se})  # fmt: skip
    d = pl.DataFrame(rows)
    if not by:
        return d
    d = d.with_columns(pl.col(c).cast(R.groups.schema[c]) for c in by)  # the bands and the roles in their order
    return _large(R, d).sort("window", *by, maintain_order=True)


def weight_stability(R: Results, model: str = GATE_MODEL) -> pl.DataFrame:
    """Do the seeds give the same weights? For every pair of seeds and source, on the events where the source has a
    history (its weight is 0 elsewhere, whatever the seed): ``window``, ``source``, ``seed_a``, ``seed_b``,
    ``events``, ``corr`` (Pearson, event by event), ``mean_a``, ``mean_b``, ``mean_abs_diff``."""
    rows = []
    for w in R.windows:
        d = R.saved(w, "weights", model)
        seeds = sorted(d["seed"].unique())
        for i, a in enumerate(seeds):
            for b in seeds[i + 1 :]:
                pair = d.filter(pl.col("seed") == a).join(d.filter(pl.col("seed") == b), on="event_id", suffix="_b")
                for s in GATED:
                    x = pair.filter(pl.col(f"w_{s}") > 0).select(
                        pl.col(f"w_{s}").alias("a"), pl.col(f"w_{s}_b").alias("b")
                    )
                    rows.append({
                        "window": w, "source": s, "seed_a": a, "seed_b": b, "events": x.height,
                        "corr": x.select(pl.corr("a", "b")).item() if x.height > 1 else None,
                        "mean_a": x["a"].mean(), "mean_b": x["b"].mean(), "mean_abs_diff": (x["a"] - x["b"]).abs().mean(),
                    })  # fmt: skip
    return pl.DataFrame(rows)


def contrast(R: Results, source: str, by: str, first: str, last: str, only: pl.DataFrame | None = None, models=()):
    """How ``source`` counts for the group ``first`` of ``by`` minus for ``last``: its weight of the gate and, for each
    of ``models``, the AUC lost without it. One row per window and measure: ``measure``, the mean of each group
    (``mean_first``, ``mean_last``), ``diff``, ``ci_low``, ``ci_high``, ``p_value``
    (:func:`pipeline.evaluation.group_difference`)."""
    rows = []
    for w in R.windows:
        ev = _kept(R.events(w), only).filter(pl.col(by).cast(pl.String).is_in([first, last]))
        measures = {"gate weight": ev.select("event_id", pl.col(f"w_{source}").cast(pl.Float64).alias("x"))}
        for m in models:
            full, less = (V.per_event(R.positions(w, n)) for n in (m, f"{m}{X.WITHOUT}{source}"))
            measures[f"AUC lost, {m}"] = full.join(less, on="event_id", suffix="_less").select(
                "event_id", (pl.col("AUC") - pl.col("AUC_less")).alias("x")
            )
        for name, x in measures.items():
            d = ev.select("event_id", "person_id", (pl.col(by).cast(pl.String) == first).alias("f")).join(
                x, on="event_id"
            )
            means = {f"mean_{k}": d.filter(pl.col("f") == v)["x"].mean() for k, v in (("first", True), ("last", False))}
            rows.append({"window": w, "source": source, "measure": name, "first": first, "last": last, **means,
                         **V.group_difference(d["x"], d["person_id"], d["f"], R.pipeline)})  # fmt: skip
    return pl.DataFrame(rows)


def tests_table(families: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """The comparisons of every family (:func:`differences`, :func:`ablations`, :func:`contrast`) with ``p_holm``, the
    Holm correction over the comparisons of the same family and metric, both windows together. Of the metrics of
    :func:`pipeline.evaluation.compare`, only :data:`TESTED`."""
    parts = []
    for family, d in families.items():
        if "measure" in d.columns:  # a contrast: every measure tests the same claim
            what = pl.format("{} ({}): {} − {}", "measure", "source", "first", "last")
            d = d.with_columns(pl.lit("contrast").alias("metric"))
        elif "source" in d.columns:
            what = pl.format("{} − without {}", "model", "source")
        else:
            what = pl.format("{} − {}", "a", "b")
        group = [c for c in ("investor_type", "history_band", "role_group", "angel_at_cut") if c in d.columns]
        parts.append(
            d.filter(pl.col("metric").is_in([*TESTED, "contrast"])).select(
                pl.lit(family).alias("family"), "metric", "window", what.alias("comparison"),
                (pl.col(group[0]).cast(pl.String) if group else pl.lit(None, pl.String)).alias("group"),
                "diff", "ci_low", "ci_high", "p_value",
            )
        )  # fmt: skip
    return V.holm(pl.concat(parts), ["family", "metric"])
