"""Step 8: the leakage checks, run on every run (:func:`pipeline.evaluation.run` calls them).

Each check returns a count. A count on an **error** check stops the run with a
ValueError; a **report** check is only reported.

- histories: no round of person, org or network dated at or after the cut (the
  market is built on ``[cut - months, cut)`` and its bounds are checked);
- a chosen round never in a history of its event;
- an uncompleted round (only a candidate) never chosen and never in a history;
- events: ``cut <= t`` for every chosen round, and no candidate dated before the cut (it would be in
  the histories, while a chosen round never is);
- person features: no information at or after the cut (:func:`check_person_features`);
- match features: countries and quintiles never use a round on or after the
  reference date (:func:`check_reference`, every cut year);
- no outcome or snapshot column among those a model sees when it scores
  (:meth:`ChoiceData.for_scoring`), and no label either;
- no chosen company, and no candidate, in the portfolio of the person's org at the cut (org rounds
  before the cut): not new for the fund (:func:`pipeline.events.drop_org_portfolio`).
"""

from __future__ import annotations

import re

import polars as pl

from pipeline import candidates as C
from pipeline.events import chosen
from pipeline.features.match import check_reference
from pipeline.models.base import LABEL_COLUMNS, ChoiceData
from pipeline.person_features import build_person_features
from pipeline.schema import all_rounds

#: Column names that are outcomes or 2024-25 snapshots: never visible to a model.
OUTCOME_PATTERN = re.compile(
    r"IsCurrent|BusinessStatus|FinancingStatus|TotalRaised|RaisedToDate|LastFinancing|LastKnownValuation|"
    r"NewInvestors|FollowOnInvestors|ActiveInvestors|FormerInvestors|Employees|InvestorStatus|FundStatus|"
    r"TotalInvestments|AUM|DryPowder|exit|survival|outcome",
    re.IGNORECASE,
)


def history_checks(data: ChoiceData) -> dict[str, int]:
    """Histories: no round at or after the cut, never a chosen round; the market window ends at the cut."""
    out = {"history rounds at or after the cut": 0, "chosen round in a history": 0}
    open_ids = data.tables["uncompleted_rounds"]["round_id"].implode()
    out["uncompleted round chosen or in a history"] = (
        chosen(data.events).filter(pl.col("round_id").is_in(open_ids)).height
        + data.histories.rounds.filter(pl.col("round_id").is_in(open_ids)).height  # the market
    )
    ev = data.events.select("event_id", "cut")
    picks = chosen(data.events).select("event_id", "round_id")
    for source in ("person", "org", "network"):
        for f in data.histories.batches(source, data.events["event_id"]):  # frame() itself raises on a late row
            out["history rounds at or after the cut"] += (
                f.join(ev, on="event_id").filter(pl.col("date") >= pl.col("cut")).height
            )
            out["chosen round in a history"] += f.join(picks, on=["event_id", "round_id"]).height
            out["uncompleted round chosen or in a history"] += f.filter(pl.col("round_id").is_in(open_ids)).height
    months = data.pipeline["histories"]["market_months"]
    start = data.events.select(pl.col("cut").dt.offset_by(f"-{months}mo"))["cut"]
    out["market window not ending at the cut"] = int((start >= data.events["cut"]).sum())
    return out


def _visible_columns(data: ChoiceData) -> dict[str, list[str]]:
    view = data.subset(data.events.head(1)).for_scoring() if data.events.height else None
    if view is None:
        return {}
    cols = {f"tables.{n}": t.columns for n, t in data.tables.items() if not n.startswith("_")}
    cols |= {
        "events": view.events.columns,
        "candidates": view.candidates.columns,
        "person_features": view.person_features.columns,
    }
    return cols


def visibility_checks(data: ChoiceData) -> dict[str, int]:
    """No outcome or snapshot column among those a model sees, no label among those ``score`` receives."""
    cols = _visible_columns(data)
    outcome = [f"{t}.{c}" for t, cs in cols.items() for c in cs if OUTCOME_PATTERN.search(c)]
    labels = [f"{t}.{c}" for t in ("events", "candidates") for c in cols.get(t, []) if c in LABEL_COLUMNS[t]]
    if outcome or labels:
        print("visible to the models:", outcome + labels)
    return {"outcome or snapshot columns visible": len(outcome), "label columns visible when scoring": len(labels)}


def cut_checks(data: ChoiceData) -> dict[str, int]:
    """``cut <= t`` for every chosen round, person features and match cuts before the cut, no candidate dated
    before the cut."""
    build_person_features(data.events, data.tables, data.pipeline)  # raises on late information
    bad = 0
    for year in data.events["cut"].dt.year().unique().to_list():
        try:
            check_reference(data.tables, year)
        except ValueError:
            bad += 1
    # the candidates of an event are the pool rounds of its quarter: none may be dated before the cut
    first = (
        C.candidate_pool(data.tables, data.pipeline)
        .join(all_rounds(data.tables).select("round_id", "date"), on="round_id")
        .group_by("quarter")
        .agg(pl.col("date").min().alias("_first"))
    )
    early = data.events.join(first, on="quarter").filter(pl.col("_first") < pl.col("cut")).height
    return {
        "cut after t": chosen(data.events).filter(pl.col("cut") > pl.col("t")).height,
        "cut years with leaking match cuts": bad,
        "events with candidates dated before the cut": early,
    }


def portfolio_checks(data: ChoiceData) -> dict[str, int]:
    """Chosen companies and candidates already in the portfolio of the org at the cut (org rounds before it)."""
    held = (
        data.histories.events.select("event_id", "org_at_t", "cut")
        .drop_nulls("org_at_t")
        .join(data.tables["org_rounds"].select("org_id", "round_id", "date"), left_on="org_at_t", right_on="org_id")
        .filter(pl.col("date") < pl.col("cut"))
        .join(data.tables["rounds"].select("round_id", "company_id"), on="round_id")
        .select("event_id", "company_id")
        .unique()
    )
    held = held.join(data.events.select("event_id"), on="event_id")
    n_chosen = chosen(data.events).select("event_id", "company_id").join(held, on=["event_id", "company_id"]).height
    n_cand = n_total = 0
    company = all_rounds(data.tables).select("round_id", "company_id")
    for b in data.batches():
        others = b.candidates.filter(~pl.col("is_chosen"))
        n_total += others.height
        n_cand += others.join(company, on="round_id").join(held, on=["event_id", "company_id"]).height
    return {
        "chosen company in the portfolio of the org at the cut": n_chosen,
        "candidates in the portfolio of the org at the cut": n_cand,
        "candidates (not chosen), total": n_total,
    }


ERROR_CHECKS = (
    "history rounds at or after the cut",
    "chosen round in a history",
    "uncompleted round chosen or in a history",
    "market window not ending at the cut",
    "cut after t",
    "cut years with leaking match cuts",
    "events with candidates dated before the cut",
    "outcome or snapshot columns visible",
    "label columns visible when scoring",
    "chosen company in the portfolio of the org at the cut",
    "candidates in the portfolio of the org at the cut",
)


def run_checks(datasets: list[ChoiceData], *, portfolio: bool = True) -> pl.DataFrame:
    """Every check on every dataset (for example a window's train, val and test).

    :return: ``check``, ``n`` (summed over the datasets), ``kind`` (error / report).
    :raises ValueError: If an error check counts anything.
    """
    total: dict[str, int] = {}
    for d in datasets:
        if d.events.height == 0:
            continue
        parts = [history_checks(d), cut_checks(d), visibility_checks(d)] + ([portfolio_checks(d)] if portfolio else [])
        for part in parts:
            for k, v in part.items():
                total[k] = total.get(k, 0) + v
    report = pl.DataFrame(
        [(k, v, "error" if k in ERROR_CHECKS else "report") for k, v in total.items()],
        schema=["check", "n", "kind"],
        orient="row",
    )
    failed = report.filter((pl.col("kind") == "error") & (pl.col("n") > 0))
    if failed.height:
        raise ValueError(
            "leakage checks failed: " + "; ".join(f"{c} ({n})" for c, n in failed.select("check", "n").iter_rows())
        )
    return report
