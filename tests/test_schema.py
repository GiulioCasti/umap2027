import polars as pl
import pytest

from pipeline import schema
from synthetic import make_tables


def test_synthetic_tables_are_valid():
    schema.validate(make_tables())


@pytest.mark.parametrize(
    "break_it, message",
    [
        (lambda t: t.pop("orgs"), "orgs: missing table"),
        (lambda t: t.update(rounds=t["rounds"].with_columns(pl.lit(0.0).alias("amount"))), "amount <= 0"),
        (lambda t: t.update(rounds=t["rounds"].with_columns(pl.lit("Seed Round").alias("stage"))), "stage outside"),
        (
            lambda t: t.update(rounds=t["rounds"].with_columns(pl.lit("2099Q9").alias("quarter"))),
            "quarter inconsistent",
        ),
        (lambda t: t.update(people=pl.concat([t["people"], t["people"]])), "people: duplicated key"),
        (
            lambda t: t.update(person_rounds=t["person_rounds"].with_columns(pl.lit("RX").alias("round_id"))),
            "not in rounds",
        ),
        (
            lambda t: t.update(person_rounds=t["person_rounds"].with_columns(pl.lit("O1").alias("org_id"))),
            "angel round with an org_id",
        ),
        (
            lambda t: t.update(companies=t["companies"].with_columns(pl.col("year_founded").cast(pl.String))),
            "year_founded: String",
        ),
    ],
)
def test_violations_are_caught(break_it, message):
    tables = make_tables()
    break_it(tables)
    with pytest.raises(ValueError, match=message):
        schema.validate(tables)


def test_uncompleted_rounds_rules():
    from synthetic import make_random_tables

    t = make_random_tables()
    u = t["uncompleted_rounds"]
    broken = {
        "null amount": {"uncompleted_rounds": u.with_columns(pl.lit(None, dtype=pl.Float64).alias("amount"))},
        "date not declared": {"uncompleted_rounds": u.with_columns(pl.lit("jan1").alias("date_quality"))},
        "round also in rounds": {"rounds": pl.concat([t["rounds"], u.head(1)])},
        "completed round in the quarter": {
            "rounds": pl.concat([t["rounds"], u.head(1).with_columns(pl.lit("RX").alias("round_id"))])
        },
    }
    for message, change in broken.items():
        with pytest.raises(ValueError, match=message):
            schema.validate({**t, **change})


def test_adapter_keeps_the_uncompleted_rounds_open_in_a_known_quarter():
    from datetime import date

    from pipeline.adapters import pitchbook as pb
    from pipeline.config import load_pipeline_config

    rows = [
        ("D1", "C1", date(2023, 5, 1), "Completed", 1.0, True),
        ("D2", "C1", date(2023, 6, 1), "Failed/Cancelled", 1.0, True),  # C1 closed a round in the quarter
        ("D3", "C1", date(2023, 8, 1), "Failed/Cancelled", 1.0, True),  # kept
        ("D4", "C2", date(2023, 5, 1), "Announced/In Progress", None, True),  # no amount
        ("D5", "C2", date(2023, 1, 1), "Failed/Cancelled", 1.0, True),  # 1 January
        ("D6", "C2", date(2023, 5, 1), "Upcoming", 1.0, True),  # a planned date
        ("D7", "C2", date(2023, 5, 1), "Postponed", 1.0, False),  # date repaired
        ("D8", "C3", date(2023, 5, 1), "Announced/In Progress", 2.0, True),  # kept
        ("D9", "C4", None, "Failed/Cancelled", 1.0, False),  # no date
    ]
    deals = pl.DataFrame(
        rows, schema=["DealID", "CompanyID", "DealDate", "DealStatus", "DealSize", "_d"], orient="row"
    ).with_columns(
        pl.lit("Seed Round").alias("DealType"), pl.when(pl.col("_d")).then(pl.col("DealDate")).alias("_declared")
    )
    options = load_pipeline_config()["pitchbook"]
    rounds = pb.build_rounds(deals, options)
    assert rounds["round_id"].to_list() == ["D1"]
    assert pb.build_uncompleted_rounds(deals, rounds, options)["round_id"].to_list() == ["D8", "D3"]
