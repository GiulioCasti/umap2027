"""The startup of a round uses only information dated in the year before the round."""

from datetime import date

import polars as pl
from polars.testing import assert_frame_equal

from pipeline.adapters.pitchbook import startups as St
from pipeline.adapters.pitchbook.people import ROLE_GROUPS

ROUNDS = pl.DataFrame({"round_id": ["R1", "R2", "R3"], "company_id": ["C1", "C2", "C3"],
                       "date": [date(2022, 5, 1), date(2022, 7, 1), date(2021, 2, 1)]})
COMPANIES = pl.DataFrame({"company_id": ["C1", "C2", "C3"], "year_founded": [2018, 2019, 2020]})
NON_VC = ["Accelerator/Incubator", "Grant"]


def deals(future: bool) -> pl.DataFrame:
    rows = [("C1", date(2019, 3, 1), "Accelerator/Incubator", "Completed"), ("C2", date(2020, 6, 1), "Seed Round", "Completed"),
            ("C2", date(2020, 9, 1), "Grant", "Failed")]
    if future:  # the round's own year and later: never seen
        rows += [("C2", date(2022, 1, 1), "Grant", "Completed"), ("C3", date(2021, 1, 1), "Seed Round", "Completed")]
    return pl.DataFrame(rows, schema=["CompanyID", "DealDate", "DealType", "DealStatus"], orient="row")


def board(future: bool) -> pl.DataFrame:
    rows = [("C1", "P1", "Co-Founder & CEO", None, None),          # founder without a date: from the founding year
            ("C1", "P2", "CTO", "03/01/2021", None),                 # present in 2021
            ("C1", "P4", "Advisor", None, None),                     # no date, not a founder: left out
            ("C1", "P5", "COO", "01/01/2018", "06/01/2019"),          # left before 2021
            ("C2", "P6", "Founder's Associate", None, None)]         # not a founder
    if future:
        rows += [("C1", "P3", "CFO", "02/01/2022", None), ("C2", "P7", "CEO", "01/01/2022", None)]
    return pl.DataFrame(rows, schema=["CompanyID", "PersonID", "FullTitle", "StartDate", "EndDate"], orient="row")


def experience(future: bool) -> pl.DataFrame:
    rows = [("P1", 2015, 1, 0, 0), ("P1", 2019, 2, 1, 0), ("P2", 2010, 3, 0, 1), ("P5", 2012, 1, 0, 0)]
    if future:
        rows += [("P1", 2022, 5, 2, 1), ("P2", 2023, 9, 0, 1), ("P3", 2020, 4, 0, 0)]
    return pl.DataFrame(rows, schema=["PersonID", "year", *ROLE_GROUPS], orient="row")


GENDER = pl.DataFrame({"person_id": ["P1", "P2", "P3"], "gender": ["Male", "Female", "Female"]})


def build(future: bool) -> pl.DataFrame:
    spells = St.team_spells(board(future), COMPANIES, "founde|founding", "founders?'?s?'? associate")
    team = St.experience_index(St.present(ROUNDS, spells), spells, experience(future), 2023)
    return St.combine(ROUNDS, St.funding_path(ROUNDS, deals(future), NON_VC), team, GENDER).sort("round_id")


def test_values():
    s = build(future=False)
    assert s["path"].to_list() == ["non_vc", "other", "first"]          # the failed grant does not count
    assert s["team_size"].to_list() == [2, None, None]                  # P1 (founder) and P2 in 2021
    assert s["team_women"].to_list() == [True, None, None]
    assert s["team_experience"][0] is not None


def test_nothing_from_the_round_year_or_later():
    assert_frame_equal(build(future=False), build(future=True))
