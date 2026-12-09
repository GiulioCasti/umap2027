import polars as pl

from pipeline import evaluation as V
from pipeline import events as E
from pipeline import schema
from pipeline.checks import run_checks
from synthetic import RANDOM_PIPELINE, make_random_tables


def test_random_tables_valid():
    schema.validate(make_random_tables())


def test_random_tables_run_the_pipeline():
    t = make_random_tables()
    ev = E.build_events(t, RANDOM_PIPELINE)
    w1 = ev.filter(pl.col("window") == "W1")
    assert w1.filter(pl.col("split") == "train").height >= 50 and w1.filter(pl.col("split") == "val").height >= 10
    angel = E.chosen(w1)["is_angel"]
    assert angel.any() and (~angel).any()
    d = V.build_choice_data(ev, t, RANDOM_PIPELINE)
    run_checks([d[("W1", s)] for s in ("train", "val", "test")])
