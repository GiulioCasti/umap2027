"""Step 7: measure any ordering.

- :func:`positions`: position of the chosen round = 1 + candidates with a higher
  score + half of the ties, and the number of candidates; knows nothing about the model.
- :func:`metrics`: the :data:`METRICS` as means over events, with the standard error of a
  bootstrap clustered by person (people are resampled, not events).
- :func:`compare`: paired differences between two runs on the same events, 95% CI.
- :func:`groups`, :func:`metrics_by_group`, :func:`compare_by_group`: the same, within groups of
  events (investor type, history band, angel or not; stage, lead and syndicate of the chosen round); the
  positions are the same, only split.
- :func:`run`: the protocol: ``fit(train, val)``, then (``refit``) ``fit(train + val,
  None)`` with the chosen settings, then positions on the test events.
- :func:`save_run`: positions per event and the configuration used, in ``results/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from pipeline.config import PROJECT_ROOT
from pipeline.events import SPLITS, history_band, with_investor_type
from pipeline.histories import Histories
from pipeline.models.base import ChoiceData, Ranker
from pipeline.person_features import build_person_features
from pipeline.schema import STAGES


def _hit(k: int):
    return lambda p: (p["position"] <= k).cast(pl.Float64)


#: Per-event value of each metric, from the positions (``position``, ``n_candidates``). With one chosen
#: round per event: HR@k = chosen in the top k; NDCG@10 = 1 / log2(1 + position) in the top 10, else 0;
#: MRR = 1 / position; AUC = 1 − (position − 1) / (n_candidates − 1), the share of the other candidates
#: ranked below the chosen one (0.5 for a random score).
METRICS = {
    "HR@1": _hit(1),
    "HR@5": _hit(5),
    "HR@10": _hit(10),
    "HR@20": _hit(20),
    "HR@50": _hit(50),
    "HR@100": _hit(100),
    "NDCG@10": lambda p: pl.Series(np.where(p["position"] <= 10, 1 / np.log2(1 + p["position"].to_numpy()), 0.0)),
    "MRR": lambda p: 1.0 / p["position"],
    "AUC": lambda p: 1 - (p["position"] - 1) / (p["n_candidates"] - 1),
}


def build_choice_data(
    events: pl.DataFrame,
    tables: dict[str, pl.DataFrame],
    pipeline: dict[str, Any],
    person_features: pl.DataFrame | None = None,
) -> dict[tuple[str, str], ChoiceData]:
    """``{(window, split): ChoiceData}`` for every window and split (possibly empty), sharing
    one :class:`Histories` and one ``person_features`` (built here if not given, e.g. by
    :func:`pipeline.store.load_common`)."""
    H = Histories(events, tables, pipeline)
    pf = person_features if person_features is not None else build_person_features(events, tables, pipeline)
    return {
        (w, s): ChoiceData(events.filter(pl.col("window") == w, pl.col("split") == s), tables, pipeline, H, pf)
        for w in pipeline["windows"]
        for s in SPLITS
    }


def positions(scores: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    """``event_id``, ``position`` of the chosen round among the event's candidates, ``n_candidates``.

    :raises ValueError: If a candidate is not scored exactly once or has a null score.
    """
    s = candidates.select("event_id", "round_id", "is_chosen").join(
        scores.select("event_id", "round_id", "score"), on=["event_id", "round_id"], how="left"
    )
    if s.height != candidates.height or scores.height != candidates.height or s["score"].is_null().any():
        raise ValueError("positions: every candidate must have exactly one non-null score")
    chosen = s.filter(pl.col("is_chosen")).select("event_id", pl.col("score").alias("_c"))
    return (
        s.join(chosen, on="event_id")
        .group_by("event_id")
        .agg(
            (1 + (pl.col("score") > pl.col("_c")).sum() + 0.5 * ((pl.col("score") == pl.col("_c")).sum() - 1))
            .cast(pl.Float64)
            .alias("position"),
            pl.len().cast(pl.Int64).alias("n_candidates"),
        )
        .sort("event_id")
    )


def evaluate(model: Ranker, data: ChoiceData) -> pl.DataFrame:
    """Positions of the chosen rounds of ``data``, scoring one quarter at a time; the model
    sees each quarter through :meth:`ChoiceData.for_scoring` (no answer).

    :return: ``event_id``, ``person_id``, ``position``, ``n_candidates``.
    """
    parts = [positions(model.score(b.for_scoring()), b.candidates) for b in data.batches()]
    return data.events.select("event_id", "person_id").join(pl.concat(parts), on="event_id").sort("event_id")


def _bootstrap(persons: pl.Series, x: pl.Series, B: int, seed: int) -> tuple[float, np.ndarray]:
    """Mean over events, and ``B`` replicates resampling people (ratio of sums)."""
    # sorted by person: group_by does not keep an order, and the replicates must not depend on it
    g = (
        pl.DataFrame({"p": persons, "x": x})
        .group_by("p")
        .agg(pl.col("x").sum().alias("s"), pl.len().alias("n"))
        .sort("p")
    )
    s, n = g["s"].to_numpy(), g["n"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(n), (B, len(n)))
    return float(x.mean()), s[idx].sum(1) / n[idx].sum(1)


def bootstrap_mean(values: pl.Series, persons: pl.Series, pipeline: dict[str, Any]) -> tuple[float, float]:
    """Mean of ``values`` over events and its standard error from the bootstrap clustered by person
    (for example the gate weights of a group of events)."""
    opts = pipeline["evaluation"]
    mean, reps = _bootstrap(persons, values.cast(pl.Float64), opts["bootstrap"], pipeline["seeds"]["bootstrap"])
    return mean, float(reps.std())


def metrics(pos: pl.DataFrame, pipeline: dict[str, Any]) -> pl.DataFrame:
    """One row per metric: ``mean``, ``se`` (cluster bootstrap by person), ``std_events``."""
    opts = pipeline["evaluation"]
    rows = []
    for name, f in METRICS.items():
        x = f(pos)
        mean, reps = _bootstrap(pos["person_id"], x, opts["bootstrap"], pipeline["seeds"]["bootstrap"])
        rows.append((name, mean, float(reps.std()), float(x.std())))
    return pl.DataFrame(rows, schema=["metric", "mean", "se", "std_events"], orient="row")


def compare(pos_a: pl.DataFrame, pos_b: pl.DataFrame, pipeline: dict[str, Any]) -> pl.DataFrame:
    """Paired differences a − b on the same events: ``metric``, ``diff``, ``ci_low``, ``ci_high``.

    :raises ValueError: If the two runs are not on the same events.
    """
    j = pos_a.join(pos_b.select("event_id", pl.col("position").alias("_b")), on="event_id")
    if not (j.height == pos_a.height == pos_b.height):
        raise ValueError("compare: the two runs are not on the same events")
    b = j.with_columns(pl.col("_b").alias("position"))
    opts = pipeline["evaluation"]
    rows = []
    for name, f in METRICS.items():
        mean, reps = _bootstrap(j["person_id"], f(j) - f(b), opts["bootstrap"], pipeline["seeds"]["bootstrap"])
        lo, hi = np.percentile(reps, [2.5, 97.5])
        rows.append((name, mean, float(lo), float(hi)))
    return pl.DataFrame(rows, schema=["metric", "diff", "ci_low", "ci_high"], orient="row")


#: Bands of the number of investors in the chosen round (``groups``).
SYNDICATE_BANDS = [(1, 1, "1"), (2, 3, "2–3"), (4, 6, "4–6"), (7, 10, "7–10"), (11, None, "11+")]


def groups(events: pl.DataFrame, tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """The groups of each event, one row per event.

    Of the person: ``investor_type``, ``history_band`` (past rounds), ``is_angel``. Of the chosen round,
    for the analysis only (they read the answer, never a model input): ``round_stage``, ``is_lead`` (the
    person's entity led it), ``syndicate`` (band of :data:`SYNDICATE_BANDS` of its investors in
    ``org_rounds``; "0" when none is recorded).
    """
    n = tables["org_rounds"].group_by("round_id").agg(pl.len().alias("_n"))
    band = pl.lit("0")
    for lo, hi, label in reversed(SYNDICATE_BANDS):
        band = (
            pl.when(pl.col("_n") >= lo if hi is None else pl.col("_n").is_between(lo, hi))
            .then(pl.lit(label))
            .otherwise(band)
        )
    order = ["0", *[b[2] for b in SYNDICATE_BANDS]]
    return (
        with_investor_type(events, tables["orgs"])
        .join(tables["rounds"].select("round_id", pl.col("stage").alias("round_stage")), on="round_id", how="left")
        .join(
            tables["person_rounds"].select("person_id", "round_id", "is_lead"), on=["person_id", "round_id"], how="left"
        )
        .join(n, on="round_id", how="left")
        .with_columns(pl.col("_n").fill_null(0))
        .select(
            "event_id",
            "investor_type",
            history_band(),
            "is_angel",
            pl.col("round_stage").cast(pl.Enum(list(STAGES))),
            "is_lead",
            band.cast(pl.Enum(order)).alias("syndicate"),
        )
    )


def _by_group(pos: pl.DataFrame, event_groups: pl.DataFrame, by: str):
    """``(value, rows)`` for each value of ``by``, in its order (the bands from the shortest history)."""
    j = pos.join(event_groups.select("event_id", by), on="event_id")
    for value in j[by].unique().sort().to_list():
        yield value, j.filter(pl.col(by) == value)


def metrics_by_group(pos: pl.DataFrame, event_groups: pl.DataFrame, by: str, pipeline: dict[str, Any]) -> pl.DataFrame:
    """:func:`metrics` within each value of ``by`` (a column of :func:`groups`): ``by``, ``events``,
    ``people``, ``metric``, ``mean``, ``se``. Small groups have wide errors: read ``people`` too."""
    parts = [
        metrics(g, pipeline).select(
            pl.lit(value).alias(by),
            pl.lit(g.height).alias("events"),
            pl.lit(g["person_id"].n_unique()).alias("people"),
            "metric",
            "mean",
            "se",
        )
        for value, g in _by_group(pos, event_groups, by)
    ]
    return pl.concat(parts)


def compare_by_group(
    pos_a: pl.DataFrame, pos_b: pl.DataFrame, event_groups: pl.DataFrame, by: str, pipeline: dict[str, Any]
) -> pl.DataFrame:
    """:func:`compare` (a − b) within each value of ``by``: ``by``, ``events``, ``metric``, ``diff``,
    ``ci_low``, ``ci_high``."""
    parts = []
    for value, a in _by_group(pos_a, event_groups, by):
        b = pos_b.join(a.select("event_id"), on="event_id")
        parts.append(
            compare(a.drop(by), b, pipeline).select(pl.lit(value).alias(by), pl.lit(a.height).alias("events"), pl.all())
        )
    return pl.concat(parts)


def _checked(data: dict[tuple[str, str], ChoiceData], window: str) -> tuple[ChoiceData, ChoiceData, ChoiceData]:
    """The window's train, val and test, after the leakage checks (run once per window, kept on ``test.checks``)."""
    from pipeline.checks import run_checks

    train, val, test = (data[(window, s)] for s in ("train", "val", "test"))
    if getattr(test, "checks", None) is None:
        test.checks = run_checks([train, val, test])
    return train, val, test


def validate(
    model: Ranker, data: dict[tuple[str, str], ChoiceData], window: str, active_sources: tuple[str, ...] | None = None
) -> pl.DataFrame:
    """Fit on the window's train only and score its validation events: the set on which
    settings, variants and hyper-parameters are chosen. The test stays for :func:`run`.

    The leakage checks run first, as in :func:`run`.

    :return: Positions of the validation events (:func:`evaluate`).
    """
    train, val, _ = _checked(data, window)
    model.fit(train, None, tuple(active_sources or train.pipeline["sources"]))
    return evaluate(model, val)


def run(
    model: Ranker,
    data: dict[tuple[str, str], ChoiceData],
    window: str,
    active_sources: tuple[str, ...] | None = None,
    refit: bool = True,
) -> pl.DataFrame:
    """Fit on the window's train (val for early stopping / settings), refit on train + val, score the test.

    The leakage checks (:func:`pipeline.checks.run_checks`) run first, once per window
    and ``data``: a failed check stops the run.

    :param active_sources: Default ``pipeline["sources"]``: the ablations.
    :return: Positions of the test events (:func:`evaluate`).
    """
    train, val, test = _checked(data, window)
    active = tuple(active_sources or train.pipeline["sources"])
    model.fit(train, val, active)
    if refit:
        model.fit(train.subset(pl.concat([train.events, val.events])), None, active)
    return evaluate(model, test)


def save_run(name: str, pos: pl.DataFrame, pipeline: dict[str, Any], root: Path | None = None, **info: Any) -> Path:
    """Write ``<root>/<name>/positions.parquet`` and ``config.yaml`` (the pipeline used, plus ``info``);
    ``root`` defaults to ``results/``."""
    out = (PROJECT_ROOT / "results" if root is None else Path(root)) / name
    out.mkdir(parents=True, exist_ok=True)
    pos.write_parquet(out / "positions.parquet")
    (out / "config.yaml").write_text(
        yaml.safe_dump(
            {"run": {"name": name, **info}, "pipeline": pipeline},
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=None,
        )
    )
    return out
