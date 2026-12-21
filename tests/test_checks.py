import polars as pl
import pytest

from pipeline import checks as K
from pipeline import evaluation as V
from test_models import LatestFirst, data


def test_checks_pass_and_nothing_in_the_portfolio_of_the_org_at_the_cut():
    d = data()
    report = {
        r["check"]: (r["n"], r["kind"])
        for r in K.run_checks([d[("W1", s)] for s in ("train", "val", "test")]).iter_rows(named=True)
    }
    assert all(n == 0 for n, kind in report.values() if kind == "error")
    assert report["chosen company in the portfolio of the org at the cut"] == (0, "error")
    assert report["candidates in the portfolio of the org at the cut"] == (0, "error")


def test_run_calls_the_checks_once():
    d = data()
    test = d[("W1", "test")]
    V.run(LatestFirst(), d, "W1")
    first = test.checks
    V.run(LatestFirst(), d, "W1")  # second model on the same data: not checked again
    assert first is not None and test.checks is first


def test_outcome_column_stops_the_run():
    d = data()
    test = d[("W1", "test")]
    test.tables["companies"] = test.tables["companies"].with_columns(pl.lit("Out of Business").alias("BusinessStatus"))
    with pytest.raises(ValueError, match="outcome or snapshot columns visible"):
        K.run_checks([test], portfolio=False)


def shift_t(by):
    """``choices`` with every chosen round's date moved by ``by``."""
    return pl.col("choices").list.eval(pl.element().struct.with_fields(pl.field("t").dt.offset_by(by)))


def test_cut_after_t_stops_the_run():
    d = data()
    test = d[("W1", "test")]
    test.events = test.events.with_columns(shift_t("-1y"))
    with pytest.raises(ValueError, match="cut after t"):
        K.run_checks([test], portfolio=False)


def test_cut_inside_the_quarter_stops_the_run():
    # a cut moved into the quarter leaves candidates of that quarter dated before it
    d = data()
    test = d[("W1", "test")]
    test.events = test.events.with_columns(pl.col("cut").dt.offset_by("1mo"), shift_t("1mo"))
    with pytest.raises(ValueError, match="events with candidates dated before the cut"):
        K.run_checks([test], portfolio=False)


def test_scoring_view_hides_the_answer():
    b = next(data()[("W1", "test")].batches()).for_scoring()
    assert "is_chosen" not in b.candidates.columns and "choices" not in b.events.columns
    # nothing of the chosen rounds: not their dates (they give the round away), nor the entity, org or capacity
    assert not {"round_id", "t", "entity_id", "org_id", "is_angel"} & set(b.events.columns)


def test_uncompleted_round_in_a_history_stops_the_run():
    test = data()[("W1", "test")]
    past = test.histories.rounds["round_id"][0]
    row = test.tables["rounds"].filter(pl.col("round_id") == past)
    test.tables = {**test.tables, "uncompleted_rounds": row}  # a round of the market declared uncompleted
    with pytest.raises(ValueError, match="uncompleted round chosen or in a history"):
        K.run_checks([test], portfolio=False)
