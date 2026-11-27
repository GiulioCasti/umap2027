"""A tiny dataset already in the common schema: the fake adapter of the tests."""

from datetime import date

import polars as pl

from p1pipe import schema


def make_tables() -> dict[str, pl.DataFrame]:
    """Two companies, four rounds, one VC partner (P1, fund O1) and one angel (P2).

    R1 (C1, 2021) P1 for O1 -> new; R2 (C2, 1 Jan 2022) P2 as angel, O1 also in it
    (org_rounds only); R3 (C1, 2022) P1 again -> person follow-on; R4 (C2, 2023) P1
    for O1 -> fund follow-on according to org_rounds, new according to person_rounds.
    """
    S = schema.SCHEMA
    rounds = pl.DataFrame(
        {
            "round_id": ["R1", "R2", "R3", "R4"],
            "company_id": ["C1", "C2", "C1", "C2"],
            "date": [date(2021, 3, 10), date(2022, 1, 1), date(2022, 5, 2), date(2023, 6, 1)],
            "stage": ["Seed", "Angel", "Early", "Seed"],
            "amount": [1.5, None, 4.0, 2.0],
            "date_quality": ["declared", "jan1", "declared", "declared"],
        }
    ).with_columns(schema.quarter_of(pl.col("date")).alias("quarter")).select(list(S["rounds"]))
    companies = pl.DataFrame(
        {
            "company_id": ["C1", "C2"], "sector": ["IT", "B2C"], "industry_group": ["Software", "Retail"],
            "industry_code": ["SaaS", "Shops"], "verticals": [["FinTech"], []], "country": ["Italy", "France"],
            "year_founded": [2019, None],
        },
        schema=S["companies"],
    )
    people = pl.DataFrame({"person_id": ["P1", "P2"], "n_angel_rounds": [0, 1], "n_other_rounds": [3, 0]})
    orgs = pl.DataFrame(
        {"org_id": ["O1"], "org_type": ["Venture Capital"], "org_category": ["Venture Capital"], "year_founded": [2010]}
    )
    person_rounds = pl.DataFrame(
        {
            "person_id": ["P1", "P2", "P1", "P1"], "round_id": ["R1", "R2", "R3", "R4"],
            "date": [date(2021, 3, 10), date(2022, 1, 1), date(2022, 5, 2), date(2023, 6, 1)],
            "entity_id": ["O1", "A2", "O1", "O1"], "org_id": ["O1", None, "O1", "O1"],
            "is_angel": [False, True, False, False], "is_lead": [True, False, False, False],
        },
        schema=S["person_rounds"],
    )
    org_rounds = pl.DataFrame(
        {"org_id": ["O1", "O1", "O1", "O1"], "round_id": ["R1", "R2", "R3", "R4"],
         "date": [date(2021, 3, 10), date(2022, 1, 1), date(2022, 5, 2), date(2023, 6, 1)],
         "fund_ids": [["F1"], [], [], ["F1"]], "is_lead": [True, False, False, True]},
        schema=S["org_rounds"],
    )
    affiliations = pl.DataFrame(
        {"person_id": ["P1", "P1"], "org_id": ["O1", "O1"], "start_year": [2015, None],
         "end_year": [None, None], "date_quality": ["declared", "undated"], "role": ["Principal", "Partner"]},
        schema=S["affiliations"],
    )
    org_years = pl.DataFrame(
        {"org_id": ["O1", "O1", "O1"], "year": [2021, 2022, 2023], "n_investments": [10, 14, 20],
         "median_round_amount": [1.5, 2.0, 2.0]},
        schema=S["org_years"],
    )
    return {
        "rounds": rounds, "companies": companies, "people": people, "orgs": orgs,
        "person_rounds": person_rounds, "org_rounds": org_rounds, "affiliations": affiliations, "org_years": org_years,
    }
