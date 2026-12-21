"""The PitchBook adapter on small CSVs: dates repaired, fund affiliations dated, org sizes year by year."""

from datetime import date
from pathlib import Path

import polars as pl

from pipeline.adapters import pitchbook as pb
from pipeline.adapters.pitchbook.people import fund_affiliations
from pipeline.config import PanelConfig


def write_tables(root: Path, tables: dict[str, list[list[str]]]) -> PanelConfig:
    for name, rows in tables.items():
        (root / f"{name}.csv").write_text("\n".join(",".join(r) for r in rows) + "\n")
    return PanelConfig(raw_dir=root)


def test_undated_rounds_between_two_dated_ones_are_spread_over_the_gap():
    d = [date(2015, 5, 1), None, None, date(2021, 3, 1), None]  # the last one has no dated round after it
    raw = pl.DataFrame({"DealID": list("abcde"), "CompanyID": ["C"] * 5, "DealNo": [1, 2, 3, 4, 5], "DealDate": d})
    got = pb.repair_dates(raw).sort("DealNo")
    assert got["DealDate"].to_list() == [d[0], date(2017, 1, 1), date(2019, 1, 1), d[3], None]
    assert got["_declared"].to_list() == d


def test_fund_affiliation_is_the_later_of_vintage_and_arrival(tmp_path):
    tables = {
        "PersonPositionRelation": [
            ["PersonID", "EntityID", "StartDate"],
            ["P1", "INV1", "03/01/2010"],
            ["P4", "INV1", "01/01/2000"],
        ],
        "PersonAffiliatedFundRelation": [
            ["PersonID", "FundID", "InvestorID"],
            ["P1", "F1", "INV1"],
            ["P1", "F2", "INV1"],
            ["P2", "F3", "INV2"],
            ["P3", "F4", "INV3"],
        ],
        "Fund": [["FundID", "Vintage"], ["F1", "2008"], ["F2", "2016"], ["F3", ""], ["F4", "2019"]],
    }
    people = pl.DataFrame({"PersonID": ["P1", "P2", "P3"]})  # P4 is not covered
    aff = fund_affiliations(write_tables(tmp_path, tables), people).sort("FundID")
    assert aff["AffiliationYear"].to_list() == [2010, 2016, None, 2019]


def test_org_years_cumulate_completed_deals_up_to_the_year(tmp_path):
    tables = {
        "Deal": [
            ["DealID", "DealDate", "DealSize", "DealStatus"],
            ["D1", "01/10/2019", "2", "Completed"],
            ["D2", "06/01/2021", "4", "Completed"],
            ["D3", "07/01/2021", "", "Completed"],
            ["D4", "03/01/2020", "9", "Failed/Cancelled"],  # nobody invested in it
            ["D5", "", "9", "Completed"],  # no year
        ],
        "DealInvestorRelation": [["DealID", "InvestorID"], *[[f"D{i}", "O1"] for i in range(1, 6)], ["D1", "O2"]],
    }
    got = pb.build_org_years(write_tables(tmp_path, tables), pl.DataFrame({"org_id": ["O1"]}))
    assert got.rows() == [("O1", 2019, 1, 2.0), ("O1", 2021, 3, 3.0)]
