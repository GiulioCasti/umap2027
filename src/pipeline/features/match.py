"""Step 6 (optional, for the models that ask): how well a candidate matches each source.

Every round gets five categorical attributes of its own:

- ``sector``: the company's industry group (41 groups, "na" if unknown);
- ``stage``: Angel, Seed, Early, Later;
- ``country``: the 25 most frequent countries of the rounds before the reference
  date, else "other";
- ``size``: quintile of the amount among the rounds before the reference date
  ("0"-"4"), "na" if undeclared;
- ``age``: company age at the round, bands 0, 1, 2, 3-4, 5-7, 8+ ("0"-"5"), "-1"
  if unknown.

Two more, of the startup as of the year before the round (table ``startups``), when
``features.match.attributes`` lists them:

- ``path``: first, other, non_vc (earlier deals), "na" if unknown;
- ``team_size``: people in the team, "1"-"10" (10 = ten or more), "na" if unknown.

The **reference date** of an event is 1 January of its cut's year: countries and
quintiles never see a round on or after it, so never one at or after the cut.

For each event, source and attribute, the profile is the share of each value in
the source's history, smoothed towards the uniform: ``(w_v + alpha / K) / (n + alpha)``,
with ``w_v`` the history rounds with value v, ``n`` their number and K the values of the
attribute (smoothing towards the market would put its popularity in every source's columns:
the market has its own, the log of each value's share in the ``market_months`` before the
cut). A candidate's column is the log of its value's profile.

The numeric attributes (:data:`NUMERIC`) are a binned kernel density: before the
smoothing, each history round's weight is spread over the bins with a Gaussian kernel
of bandwidth ``features.match.kernel[attribute]`` (in the attribute's units), so a
team of 5 also counts a little for 4 and 6. "na" is a value of its own, never spread.

"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import polars as pl

from pipeline.histories import Histories
from pipeline.schema import all_rounds

ATTRIBUTES = ("sector", "stage", "country", "size", "age")
#: Grid step of each numeric attribute, in its units (the bin label times the step is the value).
NUMERIC = {"team_size": 1.0}
TEAM_SIZE_MAX = 10
N_COUNTRIES = 25
AGE_BANDS = [0, 1, 2, 4, 7]  # upper bounds of bands "0".."4"; above -> "5"
PRIOR_EPS = 1e-4  # every value gets eps * N pseudo-rounds in the market prior: no share is zero


def _with_company(rounds: pl.DataFrame, tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    return rounds.join(
        tables["companies"].select("company_id", "industry_group", "country", "year_founded"),
        on="company_id",
        how="left",
    )


def reference_cuts(tables: dict[str, pl.DataFrame], year: int) -> tuple[list[str], list[float]]:
    """The countries kept and the four quintile cut points, from the rounds before 1 January ``year``."""
    past = _with_company(tables["rounds"], tables).filter(pl.col("date") < date(year, 1, 1))
    top = (
        past.drop_nulls("country")
        .group_by("country")
        .len()
        .sort("len", "country", descending=[True, False])
        .head(N_COUNTRIES)
    )
    amounts = past["amount"].drop_nulls().to_numpy()
    qs = np.quantile(amounts, [0.2, 0.4, 0.6, 0.8]).tolist() if len(amounts) else []  # no past amount: all in "0"
    return top["country"].to_list(), qs


def check_reference(tables: dict[str, pl.DataFrame], year: int) -> None:
    """The cuts of ``year`` are the same when every round on or after 1 January ``year`` is removed.

    :raises ValueError: If a later round changes the countries or the quintiles.
    """
    cut_tables = {**tables, "rounds": tables["rounds"].filter(pl.col("date") < date(year, 1, 1))}
    if reference_cuts(tables, year) != reference_cuts(cut_tables, year):
        raise ValueError(f"match: countries or quintiles of {year} depend on rounds on or after 1 January {year}")


def attributes(pipeline: dict[str, Any]) -> tuple[str, ...]:
    """The attributes of ``features.match.attributes`` (default :data:`ATTRIBUTES`)."""
    return tuple(pipeline["features"]["match"].get("attributes", ATTRIBUTES))


def _startup_attributes(startups: pl.DataFrame, names: list[str]) -> pl.DataFrame:
    exprs = {
        "path": pl.col("path"),
        "team_size": pl.col("team_size").clip(1, TEAM_SIZE_MAX).cast(pl.String),
    }
    return startups.select("round_id", *[exprs[a].alias(a) for a in names])


def round_attributes(
    tables: dict[str, pl.DataFrame], year: int, attributes: tuple[str, ...] = ATTRIBUTES
) -> pl.DataFrame:
    """The ``attributes`` of every round (uncompleted ones included), with countries and quintiles from the rounds before 1 January ``year``."""
    r = _with_company(all_rounds(tables), tables)
    top, qs = reference_cuts(tables, year)
    age = pl.col("date").dt.year() - pl.col("year_founded")
    age_band = pl.lit("5")
    for i, hi in reversed(list(enumerate(AGE_BANDS))):
        age_band = pl.when(age <= hi).then(pl.lit(str(i))).otherwise(age_band)
    out = r.select(
        "round_id",
        "date",
        pl.col("industry_group").fill_null("na").alias("sector"),
        "stage",
        pl.when(pl.col("country").is_in(top)).then(pl.col("country")).otherwise(pl.lit("other")).alias("country"),
        # quintile = how many of the four cut points are <= the amount (as np.digitize)
        pl.when(pl.col("amount").is_null())
        .then(pl.lit("na"))
        .otherwise(
            pl.sum_horizontal([pl.lit(0, dtype=pl.Int8)] + [(pl.col("amount") >= q).cast(pl.Int8) for q in qs]).cast(
                pl.String
            )
        )
        .alias("size"),
        pl.when(age.is_null()).then(pl.lit("-1")).otherwise(age_band).alias("age"),
    )
    extra = [a for a in attributes if a not in ATTRIBUTES]
    if extra:
        out = out.join(_startup_attributes(tables["startups"], extra), on="round_id", how="left").with_columns(
            pl.col(extra).fill_null("na")
        )
    return out.select("round_id", "date", *attributes)


def market_prior(attrs: pl.DataFrame, ev: pl.DataFrame, months: int, uncompleted: pl.Series) -> pl.DataFrame:
    """(event_id, attribute, value, p): share of each value among the completed rounds in [cut - months, cut),
    for every attribute of ``attrs``. ``uncompleted``: the round ids of ``attrs`` that never closed, not counted
    (their values stay in the grid: they are candidates)."""
    rounds = attrs.filter(~pl.col("round_id").is_in(uncompleted.implode())).sort("date")
    dates = rounds["date"]
    cut = ev["cut"]
    start = ev.select(pl.col("cut").dt.offset_by(f"-{months}mo"))["cut"]
    n = (dates.search_sorted(cut, side="left") - dates.search_sorted(start, side="left")).cast(pl.Float64)
    parts = []
    for a in [c for c in attrs.columns if c not in ("round_id", "date")]:
        values = attrs[a].unique().sort()
        for v in values:
            d = rounds.filter(pl.col(a) == v)["date"]
            c = (d.search_sorted(cut, side="left") - d.search_sorted(start, side="left")).cast(pl.Float64)
            parts.append(
                pl.DataFrame(
                    {
                        "event_id": ev["event_id"],
                        "attribute": a,
                        "value": v,
                        "count": c,
                        "n": n,
                        "k": float(len(values)),
                    }
                )
            )
    return pl.concat(parts).select(
        "event_id",
        "attribute",
        "value",
        ((pl.col("count") + PRIOR_EPS * pl.col("n")) / (pl.col("n") * (1 + PRIOR_EPS * pl.col("k")))).alias("p"),
    )


def _spread(weights: pl.DataFrame, values: pl.Series, attribute: str, bandwidth: float) -> pl.DataFrame:
    """The weights of a numeric attribute spread over its bins by a Gaussian kernel (each bin's mass kept)."""
    grid = [v for v in values.to_list() if v != "na"]
    step = NUMERIC[attribute]
    k = pl.DataFrame(
        [(u, v, float(np.exp(-0.5 * ((int(u) - int(v)) * step / bandwidth) ** 2))) for u in grid for v in grid],
        schema=["value", "_to", "_k"],
        orient="row",
    ).with_columns(pl.col("_k") / pl.col("_k").sum().over("value"))
    own = weights.filter(pl.col("attribute") == attribute)
    spread = (
        own.filter(pl.col("value") != "na")
        .join(k, on="value")
        .group_by("event_id", "attribute", "_to")
        .agg((pl.col("w") * pl.col("_k")).sum().alias("w"))
        .rename({"_to": "value"})
    )
    return pl.concat(
        [
            weights.filter(pl.col("attribute") != attribute),
            own.filter(pl.col("value") == "na"),
            spread.select(weights.columns),
        ]
    )


def profile(
    history: pl.DataFrame,
    attrs: pl.DataFrame,
    ev: pl.DataFrame,
    grid: pl.DataFrame,
    alpha: float,
    kernel: dict[str, float] | None = None,
) -> pl.DataFrame:
    """(event_id, attribute, value, logp) on the full grid of values of ``grid`` (the market's), for every
    attribute of ``attrs``, smoothed towards ``1 / K``. ``kernel``: bandwidth of each numeric attribute
    (:data:`NUMERIC`) present."""
    h = history.join(ev.select("event_id"), on="event_id").join(attrs.drop("date"), on="round_id")
    h = h.with_columns(pl.lit(1.0).alias("w"))
    n = h.group_by("event_id").len(name="n_hist")
    names = [c for c in attrs.columns if c not in ("round_id", "date")]
    weights = pl.concat(
        [
            h.group_by("event_id", pl.col(a).alias("value"))
            .agg(pl.col("w").sum())
            .with_columns(pl.lit(a).alias("attribute"))
            for a in names
        ]
    ).select("event_id", "attribute", "value", "w")
    for a in [a for a in names if a in NUMERIC]:
        weights = _spread(weights, attrs[a].unique().sort(), a, (kernel or {})[a])
    p = grid.select("event_id", "attribute", "value", (1.0 / pl.len().over("event_id", "attribute")).alias("p"))
    return (
        p.join(weights, on=["event_id", "attribute", "value"], how="left")
        .join(n, on="event_id", how="left")
        .with_columns(pl.col("w").fill_null(0.0), pl.col("n_hist").fill_null(0))
        .select(
            "event_id",
            "attribute",
            "value",
            ((pl.col("w") + alpha * pl.col("p")) / (pl.col("n_hist") + alpha)).log().alias("logp"),
        )
    )


def column_name(source: str, attribute: str) -> str:
    """``match_<source>_<attribute>``."""
    return f"match_{source}_{attribute}"


def match_features(
    candidates: pl.DataFrame,
    events: pl.DataFrame,
    tables: dict[str, pl.DataFrame],
    pipeline: dict[str, Any],
    histories: Histories | None = None,
    dtype: pl.DataType = pl.Float32,
) -> pl.DataFrame:
    """Add to ``candidates`` (``event_id``, ``round_id``, ...) one column (``dtype``) per
    (source, attribute) of ``features.match`` and one per attribute for the market,
    named by :func:`column_name`.

    Pass the candidates of a batch of events (one quarter at most): the columns are
    computed for those events only.
    """
    opts = pipeline["features"]["match"]
    names = attributes(pipeline)
    months = pipeline["histories"]["market_months"]
    ids = candidates["event_id"].unique()
    ev = events.filter(pl.col("event_id").is_in(ids.implode())).select("event_id", "cut")
    H = (
        histories
        if histories is not None
        else Histories(
            events.filter(pl.col("event_id").is_in(ids.implode())),
            tables,
            pipeline,
            pipeline["features"].get("history"),
        )
    )
    histories_of = {s: H.frame(s, ev["event_id"]).select("event_id", "round_id", "date") for s in opts["sources"]}
    out = []
    for (year,), ev_y in ev.with_columns(pl.col("cut").dt.year().alias("_y")).group_by("_y"):
        ev_y = ev_y.drop("_y")
        attrs = round_attributes(tables, int(year), names)
        prior = market_prior(attrs, ev_y, months, tables["uncompleted_rounds"]["round_id"])
        keys = ["market", *histories_of]
        grids = [prior.select("event_id", "attribute", "value", pl.col("p").log().alias("market"))]
        for s, hist in histories_of.items():
            g = profile(
                hist.join(ev_y.select("event_id"), on="event_id"), attrs, ev_y, prior, opts["alpha"], opts.get("kernel")
            )
            grids.append(g.rename({"logp": s}))
        grid = grids[0]
        for g in grids[1:]:
            grid = grid.join(g, on=["event_id", "attribute", "value"])
        c = candidates.join(ev_y.select("event_id"), on="event_id").join(attrs.drop("date"), on="round_id", how="left")
        for a in names:
            wide = grid.filter(pl.col("attribute") == a).drop("attribute").rename({s: column_name(s, a) for s in keys})
            c = c.join(wide.rename({"value": a}), on=["event_id", a], how="left")
        out.append(c.drop(*names))
    result = pl.concat(out, how="diagonal")
    cols = [c for c in result.columns if c not in candidates.columns]
    if result.select(pl.any_horizontal(pl.col(cols).is_null()).any()).item():
        raise ValueError("match_features: a candidate has a value missing from the market grid")
    return result.with_columns(pl.col(cols).cast(dtype)).sort("event_id", "round_id")
