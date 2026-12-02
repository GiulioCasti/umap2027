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
