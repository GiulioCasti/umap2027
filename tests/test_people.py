"""experience_events: lenient reproduces the copied function, strict keeps only declared dates."""

from pathlib import Path

import polars as pl

from pipeline.adapters.pitchbook import people as pp
from pipeline.config import PanelConfig

# Every step of the cascade: declared date, founding year (company wins over
# investor on a shared id), first known year, year zero; fund affiliations with
# vintage and arrival, vintage only, neither (falls back to the investor's founding).
TABLES = {
    "Company": [["CompanyID", "YearFounded"], ["C1", "2012"], ["X1", "2001"], ["C2", ""]],
    "Investor": [["InvestorID", "YearFounded"], ["INV1", "2005"], ["INV2", "1999"], ["X1", "1995"], ["INV3", "NA"]],
    "Fund": [["FundID", "Vintage"], ["F1", "2008"], ["F2", "2016"], ["F3", ""], ["F4", "2019"]],
    "PersonPositionRelation": [
        ["PersonID", "EntityID", "StartDate", "IsCurrent"],
        ["P1", "INV1", "03/01/2010", "Yes"],
        ["P2", "UNKNOWN", "", "Yes"],
        ["P3", "X1", "", "Yes"],
        ["P4", "INV1", "01/01/2000", "Yes"],
        ["P5", "UNKNOWN", "", "Yes"],
    ],
    "PersonBoardSeatRelation": [
        ["PersonID", "CompanyID", "StartDate", "IsCurrent"],
        ["P1", "C1", "", "Yes"],
        ["P2", "UNKNOWN", "NA", "No"],
    ],
    "PersonAdvisoryRelation": [["PersonID", "EntityID", "StartDate", "IsCurrent"], ["P1", "UNKNOWN", "", "Yes"]],
    "PersonAffiliatedDealRelation": [
        ["PersonID", "CompanyID", "DealDate"],
        ["P1", "C1", "06/15/2015"],
        ["P3", "C2", "NA"],
    ],
    "PersonAffiliatedFundRelation": [
        ["PersonID", "FundID", "InvestorID"],
        ["P1", "F1", "INV1"],
        ["P1", "F2", "INV1"],
        ["P2", "F3", "INV2"],
        ["P3", "F4", "INV3"],
    ],
}

COUNTERS = list(pp.ROLE_COUNTERS)
TABLES["Person"] = [
    ["PersonID", "FullName", *COUNTERS],
    # Declared counters, deliberately off for P1 (one position too many): a source
    # inconsistency is reported, never raised.
    ["P1", "A", "2", "0", "1", "0", "1", "0", "1", "2"],
    ["P2", "B", "1", "0", "0", "1", "", "", "", "1"],
    ["P3", "C", "1", "0", "", "", "", "", "1", "1"],
    ["P5", "E", "1", "0", "", "", "", "", "", ""],
]

PEOPLE = pl.DataFrame({"PersonID": ["P1", "P2", "P3", "P5"]})  # P4 is not covered

# Output of the copied experience_events (before year_rule existed) on TABLES.
EXPECTED_LENIENT = pl.DataFrame(
    {
        "PersonID": ["P1", "P1", "P1", "P1", "P2", "P3", "P3", "P5"],
        "year": [2010, 2012, 2015, 2016, 1999, 2001, 2019, 0],
        "Positions": [1, 1, 1, 1, 1, 1, 1, 1],
        "Seats": [0, 1, 1, 1, 1, 0, 0, 0],
        "OtherRoles": [2, 2, 3, 4, 1, 1, 2, 0],
    },
    schema_overrides={c: pl.Int64 for c in ("year", "Positions", "Seats", "OtherRoles")},
)


def write_tables(root: Path) -> PanelConfig:
    for name, rows in TABLES.items():
        (root / f"{name}.csv").write_text("\n".join(",".join(r) for r in rows) + "\n")
    return PanelConfig(raw_dir=root)


def test_lenient_matches_copied_function(tmp_path):
    cfg = write_tables(tmp_path)
    got = pp.experience_events(cfg, PEOPLE, year_rule="lenient")
    assert got.equals(EXPECTED_LENIENT), got
    assert pp.experience_events(cfg, PEOPLE).equals(got)  # lenient is the default


def test_strict_keeps_declared_dates_only(tmp_path):
    cfg = write_tables(tmp_path)
    events = pp.role_events(cfg, PEOPLE, year_rule="strict")
    # Every row read is still one event; the undated ones are counted apart.
    assert events.height == 13
    undated = events.filter(pl.col("origin") == "undated")
    assert undated.height == 8
    assert undated["year"].is_null().all()
    # Fund affiliations dated by vintage/arrival count as declared.
    assert events.filter(pl.col("source") == "funds", pl.col("origin") == "declared").height == 3

    got = pp.experience_events(cfg, PEOPLE, year_rule="strict")
    assert got.filter(pl.col("year") == 0).is_empty()
    assert got.filter(pl.col("PersonID") == "P1")["OtherRoles"].to_list() == [1, 2, 3]
    assert set(got["PersonID"]) == {"P1", "P3"}  # P2 and P5 have no declared date at all


def test_fund_affiliations_is_later_of_vintage_and_arrival(tmp_path):
    cfg = write_tables(tmp_path)
    aff = pp.fund_affiliations(cfg, PEOPLE).sort("FundID")
    assert aff["AffiliationYear"].to_list() == [2010, 2016, None, 2019]


def test_check_counts_both_rules(tmp_path):
    cfg = write_tables(tmp_path)
    lenient = pp.check_experience_counts(cfg, pp.experience_events(cfg, PEOPLE))
    assert lenient.filter(pl.col("counter") == "CurrentPositionsCount")["differ, counter filled"].item() == 1

    undated = pp.role_events(cfg, PEOPLE, year_rule="strict").filter(pl.col("origin") == "undated")
    strict_exp = pp.experience_events(cfg, PEOPLE, year_rule="strict")
    report = pp.check_experience_counts(cfg, strict_exp, undated=undated)
    got = dict(zip(report["counter"], report["undated"]))
    assert got == {"undated Positions": 3, "undated Seats": 2, "undated OtherRoles": 3} | {
        c: None for c in COUNTERS
    }
    # Without the undated rows the group check must fail under strict.
    try:
        pp.check_experience_counts(cfg, strict_exp)
    except ValueError:
        pass
    else:
        raise AssertionError("strict without undated should raise")
