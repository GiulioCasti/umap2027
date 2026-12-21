"""Step 7: measure any ordering.

An event (a person in a quarter) can hold several chosen rounds: every metric is computed per event and
averaged over events, each with weight 1 (D3). Positions of several seeds of a model (concatenated, with a
``seed`` column) give each metric per seed and event, averaged over the seeds per event first: the bootstrap
then resamples people as with one seed.

- :func:`positions`: for every chosen round, its score and how many negatives score higher (ties count
  half); knows nothing about the model. :func:`ranks` reads each chosen round's position among the chosen
  rounds present (the others count too: the standard definition) and the negatives.
- :func:`metrics`: the :data:`METRICS` as means over events, with the standard error of a bootstrap
  clustered by person (people are resampled, not events).
- :func:`compare`: paired differences between two runs on the same events, 95% CI, and the p-value of a
  paired t-test with errors clustered by person (:func:`paired_t_test`); :func:`holm` corrects the p-values of
  a family of comparisons. :func:`group_difference`: the difference between two groups of events.
- :func:`groups`, :func:`metrics_by_group`, :func:`compare_by_group`: the same, within groups (of the
  event: investor type and history band at the cut; of the chosen round: angel or not, stage, lead,
  syndicate). A group of chosen rounds keeps only those rounds: the others of the event are neither
  positives nor negatives there; the scores are the same, only read again.
- :func:`validate`: fit on the training events, positions on the validation (every choice is made here);
  :func:`run`: one fit on train + validation with the chosen settings, positions on the test events.
- :func:`save_run`: positions per chosen round and the configuration used, in ``results/``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from scipy.stats import t as student_t

from pipeline.config import PROJECT_ROOT
from pipeline.events import SPLITS, chosen, history_band, with_investor_type
from pipeline.histories import Histories
from pipeline.models.base import ChoiceData, Ranker
from pipeline.models.split import ANGEL
from pipeline.person_features import build_person_features
from pipeline.schema import STAGES

#: The ks of HR@k.
HR_AT = (1, 5, 10, 20, 50, 100)
#: The ks of NDCG@k (NDCG@1 is HR@1).
NDCG_AT = (5, 10, 20, 50, 100)
#: The metrics, per event: HR@k = a chosen round in the top k; NDCG@k = DCG of the chosen rounds in the top
#: k over its best value (NDCG@10 the main one); MRR = 1 / position of the first chosen round; AUC = the share of the negatives
#: ranked below a chosen round, averaged over the chosen rounds (0.5 for a random score); HR@1% and
#: Recall@1% = a chosen round in, and the share of the chosen rounds in, the top 1% of the list (rounded
#: up): they do not depend on the list's length (random: 1%), for groups and windows of different lengths.
METRICS = (*[f"HR@{k}" for k in HR_AT], *[f"NDCG@{k}" for k in NDCG_AT], "MRR", "AUC", "HR@1%", "Recall@1%")


def build_choice_data(
    events: pl.DataFrame,
    tables: dict[str, pl.DataFrame],
    pipeline: dict[str, Any],
    person_features: pl.DataFrame | None = None,
) -> dict[tuple[str, str], ChoiceData]:
    """``{(window, split): ChoiceData}`` for every window and split (possibly empty), sharing
    one :class:`Histories`, cut as ``features.history`` says (what every model reads), and one
    ``person_features`` (built here if not given, e.g. by :func:`pipeline.store.load_common`)."""
    H = Histories(events, tables, pipeline, pipeline.get("features", {}).get("history"))
    pf = person_features if person_features is not None else build_person_features(events, tables, pipeline)
    return {
        (w, s): ChoiceData(events.filter(pl.col("window") == w, pl.col("split") == s), tables, pipeline, H, pf)
        for w in pipeline["windows"]
        for s in SPLITS
    }


def positions(scores: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    """For every chosen round of ``candidates``: ``event_id``, ``round_id``, ``score``, ``neg_above`` (negatives
    with a higher score, plus half of the ties), ``n_negatives``, and its ``position`` among all the event's
    candidates and ``n_candidates`` (:func:`ranks`).

    :raises ValueError: If a candidate is not scored exactly once or has a null or NaN score.
    """
    s = candidates.select("event_id", "round_id", "is_chosen").join(
        scores.select("event_id", "round_id", "score"), on=["event_id", "round_id"], how="left"
    )
    if (
        s.height != candidates.height
        or scores.height != candidates.height
        or s["score"].is_null().any()
        or s["score"].is_nan().any()
    ):
        raise ValueError("positions: every candidate must have exactly one score, neither null nor NaN")
    pos = s.filter(pl.col("is_chosen")).drop("is_chosen")
    neg = s.filter(~pl.col("is_chosen")).select("event_id", pl.col("score").alias("_n"))
    above = (
        pos.join(neg, on="event_id")
        .group_by("event_id", "round_id")
        .agg(
            ((pl.col("_n") > pl.col("score")).sum() + 0.5 * (pl.col("_n") == pl.col("score")).sum()).alias("neg_above")
        )
    )
    n_neg = neg.group_by("event_id").len(name="n_negatives")
    return ranks(
        pos.join(above, on=["event_id", "round_id"], how="left")
        .join(n_neg, on="event_id", how="left")
        .with_columns(
            pl.col("neg_above").fill_null(0.0).cast(pl.Float64), pl.col("n_negatives").fill_null(0).cast(pl.Int64)
        )
        .sort("event_id", "round_id")
    )


def ranks(pos: pl.DataFrame) -> pl.DataFrame:
    """``pos`` (rows of :func:`positions`, any subset of the chosen rounds) with ``position``: 1 + the negatives
    and the other chosen rounds present scoring higher (ties count half), and ``n_candidates``."""
    other = pos.select("event_id", pl.col("round_id").alias("_r"), pl.col("score").alias("_s"))
    above = (
        pos.select("event_id", "round_id", "score")
        .join(other, on="event_id")
        .filter(pl.col("_r") != pl.col("round_id"))
        .group_by("event_id", "round_id")
        .agg(((pl.col("_s") > pl.col("score")).sum() + 0.5 * (pl.col("_s") == pl.col("score")).sum()).alias("_pa"))
    )
    return (
        pos.join(above, on=["event_id", "round_id"], how="left")
        .with_columns(
            (1 + pl.col("neg_above") + pl.col("_pa").fill_null(0.0)).alias("position"),
            (pl.col("n_negatives") + pl.len().over("event_id")).cast(pl.Int64).alias("n_candidates"),
        )
        .drop("_pa")
        .sort("event_id", "round_id")
    )


def _idcg(m: int) -> float:
    return sum(1 / math.log2(1 + i) for i in range(1, m + 1))


def per_event(pos: pl.DataFrame) -> pl.DataFrame:
    """One row per event of ``pos`` (:func:`positions`, any subset of the chosen rounds, with ``person_id``):
    ``event_id``, ``person_id`` and the value of each of :data:`METRICS`. With a ``seed`` column, each value is
    computed per seed and averaged over the seeds of the event."""
    if "seed" in pos.columns:
        per_seed = [per_event(p.drop("seed")) for _, p in pos.group_by("seed")]
        return pl.concat(per_seed).group_by("event_id", "person_id").mean().sort("event_id")
    r = ranks(pos)
    one = (pl.col("n_candidates") * 0.01).ceil()
    g = r.group_by("event_id", "person_id").agg(
        pl.col("position").min().alias("_first"),
        pl.len().alias("_k"),
        *[
            pl.when(pl.col("position") <= k)
            .then(1 / (1 + pl.col("position")).log(2))
            .otherwise(0.0)
            .sum()
            .alias(f"_dcg{k}")
            for k in NDCG_AT
        ],
        (1 - pl.col("neg_above") / pl.col("n_negatives").clip(lower_bound=1)).mean().alias("AUC"),
        (pl.col("position") <= one).mean().alias("Recall@1%"),
        pl.col("position").min().le(one.first()).alias("_hr1"),
    )
    idcg = {m: _idcg(m) for m in range(1, max(NDCG_AT) + 1)}
    return g.select(
        "event_id",
        "person_id",
        *[(pl.col("_first") <= k).cast(pl.Float64).alias(f"HR@{k}") for k in HR_AT],
        *[
            (pl.col(f"_dcg{k}") / pl.col("_k").clip(upper_bound=k).replace_strict(idcg, return_dtype=pl.Float64)).alias(
                f"NDCG@{k}"
            )
            for k in NDCG_AT
        ],
        (1 / pl.col("_first")).alias("MRR"),
        "AUC",
        pl.col("_hr1").cast(pl.Float64).alias("HR@1%"),
        pl.col("Recall@1%").cast(pl.Float64),
    ).sort("event_id")


def evaluate(model: Ranker, data: ChoiceData) -> pl.DataFrame:
    """Positions of the chosen rounds of ``data``, scoring one quarter at a time; the model
    sees each quarter through :meth:`ChoiceData.for_scoring` (no answer).

    :return: ``event_id``, ``person_id``, ``round_id``, ``score``, ``neg_above``, ``n_negatives`` (one row per
        chosen round).
    """
    parts = [positions(model.score(b.for_scoring()), b.candidates) for b in data.batches()]
    return (
        data.events.select("event_id", "person_id").join(pl.concat(parts), on="event_id").sort("event_id", "round_id")
    )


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
    """One row per metric (per event, then averaged over events): ``mean``, ``se`` (cluster bootstrap by
    person), ``std_events``."""
    opts = pipeline["evaluation"]
    e = per_event(pos)
    rows = []
    for name in METRICS:
        mean, reps = _bootstrap(e["person_id"], e[name], opts["bootstrap"], pipeline["seeds"]["bootstrap"])
        rows.append((name, mean, float(reps.std()), float(e[name].std() or 0.0)))  # one event: no spread
    return pl.DataFrame(rows, schema=["metric", "mean", "se", "std_events"], orient="row")


def compare(pos_a: pl.DataFrame, pos_b: pl.DataFrame, pipeline: dict[str, Any]) -> pl.DataFrame:
    """Paired differences a − b on the same events and chosen rounds: ``metric``, ``diff``, ``ci_low``, ``ci_high``
    (the cluster bootstrap) and ``p_value`` (:func:`paired_t_test`). With a ``seed`` column, each model is
    first averaged over its own seeds per event (:func:`per_event`).

    :raises ValueError: If the two runs are not on the same chosen rounds.
    """
    keys = ["event_id", "round_id"]
    if not pos_a.select(keys).unique().sort(keys).equals(pos_b.select(keys).unique().sort(keys)):
        raise ValueError("compare: the two runs are not on the same events")
    a, b = per_event(pos_a), per_event(pos_b)
    opts = pipeline["evaluation"]
    rows = []
    for name in METRICS:
        mean, reps = _bootstrap(a["person_id"], a[name] - b[name], opts["bootstrap"], pipeline["seeds"]["bootstrap"])
        lo, hi = np.percentile(reps, [2.5, 97.5])
        rows.append((name, mean, float(lo), float(hi), paired_t_test(a["person_id"], a[name] - b[name])))
    return pl.DataFrame(rows, schema=["metric", "diff", "ci_low", "ci_high", "p_value"], orient="row")


def paired_t_test(persons: pl.Series, diff: pl.Series) -> float:
    """Two-sided p-value of the paired t-test that the mean over events of ``diff`` (one value per event) is zero,
    with standard errors clustered by person: the events of a person are not independent, people are. It tests the
    mean that :func:`compare` reports, with the same clusters as its interval; with one event per person it is the
    ordinary paired t-test. 1.0 when every difference is zero or there is only one person."""
    mean = diff.mean()
    # per person, the sum of its events' deviations from the mean
    dev = pl.DataFrame({"p": persons, "d": diff - mean}).group_by("p").agg(pl.col("d").sum())["d"].to_numpy()
    n = len(dev)
    if n < 2 or (diff == 0).all():
        return 1.0
    se = math.sqrt((dev**2).sum() * n / (n - 1)) / len(diff)
    return float(2 * student_t.sf(abs(mean) / se, n - 1)) if se else 0.0


def group_difference(
    values: pl.Series, persons: pl.Series, first: pl.Series, pipeline: dict[str, Any]
) -> dict[str, float]:
    """The mean of ``values`` over the events where ``first`` is true minus the mean over the others (two groups of
    events, not paired): ``diff``, ``ci_low``, ``ci_high`` (people resampled once for both groups: a person can have
    events in each) and ``p_value`` (two-sided t-test with errors clustered by person, as :func:`paired_t_test`)."""
    d = pl.DataFrame({"p": persons, "x": values.cast(pl.Float64), "f": first})
    n1, n0 = int(first.sum()), int((~first).sum())
    m1, m0 = d.filter("f")["x"].mean(), d.filter(~pl.col("f"))["x"].mean()
    x, f = pl.col("x"), pl.col("f")
    # per person: the sums and counts of each group, and its share of the error of the difference
    g = (
        d.group_by("p")
        .agg(
            x.filter(f).sum().alias("s1"), f.sum().alias("k1"), x.filter(~f).sum().alias("s0"),
            (~f).sum().alias("k0"), pl.when(f).then((x - m1) / n1).otherwise((m0 - x) / n0).sum().alias("dev"),
        )
        .sort("p")
    )  # fmt: skip
    s1, k1, s0, k0, dev = (g[c].to_numpy() for c in ("s1", "k1", "s0", "k0", "dev"))
    n = len(g)
    idx = np.random.default_rng(pipeline["seeds"]["bootstrap"]).integers(0, n, (pipeline["evaluation"]["bootstrap"], n))
    with np.errstate(invalid="ignore", divide="ignore"):  # a replicate without one of the two groups: left out
        reps = s1[idx].sum(1) / k1[idx].sum(1) - s0[idx].sum(1) / k0[idx].sum(1)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    se = math.sqrt((dev**2).sum() * n / (n - 1))
    p = float(2 * student_t.sf(abs(m1 - m0) / se, n - 1)) if se else float(m1 == m0)
    return {"diff": m1 - m0, "ci_low": float(lo), "ci_high": float(hi), "p_value": p}


def holm(d: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """``d`` with ``p_holm``: its ``p_value`` with the Holm correction over the rows with the same ``by`` (a family
    of comparisons): below 0.05, the chance of even one false difference in the family stays under 5%."""
    # the smallest p times the size of the family, the next times one less, ..., never below the one before
    step = (pl.len() + 1 - pl.col("p_value").rank("min")) * pl.col("p_value")
    return d.with_columns(step.cum_max().clip(upper_bound=1.0).over(by, order_by="p_value").alias("p_holm"))


#: Bands of the number of investors in the chosen round (``groups``).
SYNDICATE_BANDS = [(1, 1, "1"), (2, 3, "2–3"), (4, 6, "4–6"), (7, 10, "7–10"), (11, None, "11+")]


#: The role group of the people without an org at the cut (the angels).
NO_FUND = "no fund"


def groups(events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame:
    """The groups of each chosen round, one row per chosen round (``event_id``, ``round_id``).

    Of the event (the person at the cut): ``investor_type``, ``angel_at_cut`` (no org at the cut: the groups of
    :class:`~pipeline.models.split.SplitByAngel`), ``history_band`` (past rounds), ``role_group`` (the role at
    the org at the cut, :func:`.person_features.roles`: the groups of ``person_features.role_groups``, ``other``,
    ``unknown``, and :data:`NO_FUND` for the people without an org); ``n_choices``
    (``1``, ``2``, ``3+``: how many rounds the person chose in the quarter, the answer: a check that a metric
    does not come from the events with more choices, where HR@k and MRR are easier). Of the chosen
    round, for the analysis only (they read the answer, never a model input): ``is_angel`` (the person chose as
    an angel), ``round_stage``, ``is_lead`` (the person's entity led it), ``syndicate`` (band of
    :data:`SYNDICATE_BANDS` of its investors in ``org_rounds``; "0" when none is recorded).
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
    k = pl.col("choices").list.len()
    n_choices = pl.when(k == 1).then(pl.lit("1")).when(k == 2).then(pl.lit("2")).otherwise(pl.lit("3+"))
    roles = list(dict.fromkeys([*pipeline["person_features"]["role_groups"], "other", "unknown", NO_FUND]))
    role = build_person_features(events, tables, pipeline).select(
        "event_id", pl.col("role_group").fill_null(NO_FUND).cast(pl.Enum(roles))
    )
    of_event = (
        with_investor_type(events, tables, pipeline)
        .select(
            "event_id",
            "investor_type",
            (pl.col("investor_type") == ANGEL).alias("angel_at_cut"),
            history_band(),
            n_choices.cast(pl.Enum(["1", "2", "3+"])).alias("n_choices"),
        )
        .join(role, on="event_id", how="left")
    )
    return (
        chosen(events)
        .select("event_id", "person_id", "round_id", "is_angel")
        .join(of_event, on="event_id", how="left")
        .join(tables["rounds"].select("round_id", pl.col("stage").alias("round_stage")), on="round_id", how="left")
        .join(
            tables["person_rounds"].select("person_id", "round_id", "is_lead"), on=["person_id", "round_id"], how="left"
        )
        .join(n, on="round_id", how="left")
        .with_columns(pl.col("_n").fill_null(0))
        .select(
            "event_id",
            "round_id",
            "investor_type",
            "angel_at_cut",
            "history_band",
            "role_group",
            "n_choices",
            "is_angel",
            pl.col("round_stage").cast(pl.Enum(list(STAGES))),
            "is_lead",
            band.cast(pl.Enum(order)).alias("syndicate"),
        )
        .sort("event_id", "round_id")
    )


def _by_group(pos: pl.DataFrame, event_groups: pl.DataFrame, by: str):
    """``(value, rows)`` for each value of ``by``, in its order (the bands from the shortest history): the chosen
    rounds of that value only."""
    j = pos.join(event_groups.select("event_id", "round_id", by), on=["event_id", "round_id"])
    for value in j[by].unique().sort().to_list():
        yield value, j.filter(pl.col(by) == value)


def metrics_by_group(pos: pl.DataFrame, event_groups: pl.DataFrame, by: str, pipeline: dict[str, Any]) -> pl.DataFrame:
    """:func:`metrics` within each value of ``by`` (a column of :func:`groups`): ``by``, ``events``,
    ``people``, ``metric``, ``mean``, ``se``. Small groups have wide errors: read ``people`` too."""
    parts = [
        metrics(g, pipeline).select(
            pl.lit(value, dtype=event_groups.schema[by]).alias(by),
            pl.lit(g["event_id"].n_unique()).alias("events"),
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
    ``ci_low``, ``ci_high``, ``p_value``."""
    parts = []
    for value, a in _by_group(pos_a, event_groups, by):
        b = pos_b.join(a, on=["event_id", "round_id"], how="semi")
        parts.append(
            compare(a.drop(by), b, pipeline).select(
                pl.lit(value, dtype=event_groups.schema[by]).alias(by),
                pl.lit(a["event_id"].n_unique()).alias("events"),
                pl.all(),
            )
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
    """Fit on the window's train + val, score the test. No model reads the validation set while fitting (the
    settings are chosen on it beforehand, early stopping uses the last training quarters), so one fit on train + val
    is the refit.

    The leakage checks (:func:`pipeline.checks.run_checks`) run first, once per window
    and ``data``: a failed check stops the run.

    :param active_sources: Default ``pipeline["sources"]``: the ablations.
    :param refit: False = fit on the train only, the model the settings were validated with: the robustness check
        that the order of the models does not come from the refit.
    :return: Positions of the test events (:func:`evaluate`).
    """
    train, val, test = _checked(data, window)
    active = tuple(active_sources or train.pipeline["sources"])
    model.fit(train.subset(pl.concat([train.events, val.events])) if refit else train, None, active)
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
