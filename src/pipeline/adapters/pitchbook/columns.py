"""Which columns of each raw PitchBook table the adapter reads, and why the others are left out.

``USED`` lists the columns read (by this adapter and by the copied modules it
calls), with what they are for. ``DISCARDED`` groups the others by a regular
expression on the column name, with the reason. :func:`column_report` checks both
against the real header of the CSV: a column that matches neither is reported as
"unclassified", so a new or renamed column cannot go unnoticed.
"""

from __future__ import annotations

import polars as pl

from pipeline.config import PanelConfig

TECHNICAL = ("row id and snapshot date", r"RowID|LastUpdated", "technical columns of the extraction")
NAMES = "denormalised names, readable copies of what the ids already link"

USED: dict[str, dict[str, str]] = {
    "Deal": {
        "DealID": "round id",
        "CompanyID": "company of the round",
        "DealNo": "order of the company's rounds (date repair)",
        "DealDate": "date of the round",
        "DealType": "VC round filter and stage",
        "DealStatus": "only Completed rounds",
        "DealSize": "amount (null if undeclared)",
    },
    "Company": {
        "CompanyID": "company id",
        "YearFounded": "founding year (age; date repair step 3)",
        "PrimaryIndustrySector": "sector",
        "PrimaryIndustryGroup": "industry group (41 groups)",
        "PrimaryIndustryCode": "industry code",
        "HQCountry": "country",
        "OwnershipStatus": "read by repair steps 1-2 only, which are off: never used",
        "OwnershipStatusDate": "read by repair steps 1-2 only, which are off: never used",
    },
    "CompanyVerticalRelation": {"CompanyID": "company id", "Vertical": "verticals of the company"},
    "PersonAffiliatedDealRelation": {
        "PersonID": "person",
        "DealID": "round",
        "RepresentingID": "entity the person represents on the round",
        "RepresentingEntityName": "shown in the notebook only",
    },
    "Investor": {
        "InvestorID": "investor id",
        "PrimaryInvestorType": "angel test, org type and category",
        "YearFounded": "founding year of the org (also lenient role-year cascade)",
        "TotalInvestments": "read by investor_participations; with timed=True replaced by the count rebuilt year by year",
        "MedianRoundAmount": "read by investor_participations; with timed=True replaced by the median rebuilt year by year",
    },
    "DealInvestorRelation": {
        "DealID": "round",
        "InvestorID": "investor in the round",
        "IsLeadInvestor": "lead investor of the round",
        "InvestorFundID": "fund used (org_rounds.fund_ids)",
        "InvestorStatus": "read by investor_participations, never used (follow-on is rebuilt from the dates)",
    },
    "PersonPositionRelation": {
        "PersonID": "person",
        "EntityID": "organisation of the position",
        "StartDate": "start year (affiliation, arrival at a fund manager)",
        "EndDate": "end year (declared fact: usable only if before the cut)",
        "PositionLevel": "role of the person (step 5), grouped by seniority in pipeline.yaml",
    },
    "PersonAffiliatedFundRelation": {"PersonID": "person", "FundID": "fund", "InvestorID": "firm managing the fund"},
    "Fund": {"FundID": "fund id", "Vintage": "vintage (fund affiliation year)"},
    "CompanyBoardTeamRelation": {
        "CompanyID": "company of the team",
        "PersonID": "member of the team",
        "FullTitle": "founder test (a founder without a start date is there from the founding year)",
        "StartDate": "start of the spell in the team",
        "EndDate": "end of the spell (declared fact: used only if before the year of reference)",
    },
    "Person": {"PersonID": "person id", "Gender": "team_women (a fixed attribute of the person)"},
}

# (group, regex matched on the whole column name, reason)
DISCARDED: dict[str, list[tuple[str, str, str]]] = {
    "Deal": [
        (
            "names and text",
            r"CompanyName|DealSynopsis|SiteLocation|Ticker",
            f"{NAMES}; the synopsis is free text that can mention investors and later events",
        ),
        (
            "other dates",
            r"AnnouncedDate|OriginalRegistrationDate|CurrentRegistrationDate",
            "DealDate is the date of reference of a round",
        ),
        (
            "other type labels",
            r"VCRound|DealType2|DealType3|DealClass",
            "DealType alone defines the VC rounds and their stage",
        ),
        (
            "amounts, valuations, ownership",
            r"NativeAmountOfDeal|NativeCurrencyOfDeal|DealSizeStatus|PercentAcquired|TotalInvestedEquity|PremoneyValuation|PostValuation|PostValuationStatus|InvestorOwnership|StockSplit|ContingentPayout|VCRoundUp_Down_Flat",
            "attributes of the round not used by the base features (DealSize in USD is the amount); could become features later",
        ),
        (
            "debt and add-ons",
            r"TotalNewDebt|Debts|DebtRaisedInRound|AddOn|AddOnSponsors|AddOnPlatform",
            "concern buyouts and debt, not VC rounds",
        ),
        (
            "company status and totals",
            r"BusinessStatus|FinancingStatus|RaisedToDate|TotalInvestedCapital|Employees",
            "status or running totals of the company: outcome fields must not reach a model",
        ),
        (
            "CEO",
            r"CEOPBId|CEO|CEOBiography|CEOEducation",
            "about the company's CEO, not the investor's choice; the biography is a snapshot",
        ),
        (
            "IPO details",
            r"TickerSymbol|Exchange|FilIngRange.*|NumberOfShares|MarketCapEndOfFirstTradIngDay|Price.*DaysAfterOfferIng|Price1DayAfterOfferIng",
            "concern listings, not VC rounds; prices after the offering are later than the round",
        ),
        (
            "investor lists",
            r"Investors|NewInvestors|FollowOnInvestors",
            "who took part is read, with ids, from DealInvestorRelation; new/follow-on is rebuilt from the dates (never NewInvestors/FollowOnInvestors, which are 2024-25 snapshots)",
        ),
        (
            "financials and multiples",
            r"ImpliedEV.*|Revenue.*|GrossProfit|NetIncome|EBITDA.*|TotalDebt|FiscalYear|Debt_.*|DealSize_.*|Valuation_.*",
            "company financials and valuation multiples at the deal: mostly for buyouts and largely missing for VC rounds",
        ),
        TECHNICAL,
    ],
    "Company": [
        (
            "description",
            r"CompanyName|Description|Keywords",
            "name and free text: a 2024-25 snapshot, not dated before the choice",
        ),
        (
            "names, ids, contacts, address",
            r"CompanyAlsoKnownAs|CompanyFormerName|CompanyLegalName|CikCode|Website|Exchange|Ticker|ParentCompany|ParentCompanyID|PrimaryContact.*|HQLocation|HQAddressLine.|HQCity|HQState_Province|HQPostCode|HQPhone|HQFax|HQEmail|HQGlobalRegion|HQGlobalSubRegion|AlternateOfficeCount|.*ProfileURL|PitchBookProfileLink|ProfileDataSource|PitchBookCreatedDate|Universe",
            f"{NAMES}, or contact details; only the HQ country is kept (the global region is Europe for every company)",
        ),
        (
            "status today (outcomes)",
            r"BusinessStatus|BusinessStatusDate|CompanyFinancingStatus|CompanyFinancingStatusDate|FinancingStatusNote|TotalRaised|ActiveInvestors|FormerInvestors|Employees",
            "2024-25 snapshot of the company; BusinessStatus was the survival target: outcome fields must not reach a model",
        ),
        (
            "first, last and known financings",
            r"FirstFinancing.*|LastFinancing.*|LastKnownValuation.*",
            "summaries of the rounds as of the extraction; the rounds themselves come from Deal, with their dates",
        ),
        (
            "financial statements",
            r"Revenue|GrossProfit|NetIncome|EnterpriseValue|EBITDA|EBIT|NetDebt|FiscalPeriod|PeriodEndDate",
            "last financial statements: a snapshot, not dated before the choice",
        ),
        (
            "other classifications",
            r"AllIndustries|Verticals|EmergingSpaces",
            "the primary industry is kept; verticals are read from CompanyVerticalRelation, one row per vertical",
        ),
        TECHNICAL,
    ],
    "CompanyVerticalRelation": [TECHNICAL],
    "PersonAffiliatedDealRelation": [
        (
            "copies of the deal",
            r"CompanyName|CompanyID|DealDate",
            "taken from Deal through DealID (the dates coincide on every row)",
        ),
        TECHNICAL,
    ],
    "Investor": [
        (
            "names, ids, contacts, address",
            r"InvestorName|InvestorAlsoKnownAs|InvestorFormerName|InvestorLegalName|Exchange|Ticker|Website|ParentCompanyID|ParentCompany|TradeAssociations|CikCode|HQ.*|AlternateOfficeCount|PrimaryContact.*|PitchBookProfileLink",
            f"{NAMES}, or contact details",
        ),
        (
            "description and secondary types",
            r"Description|OtherInvestorTypes",
            "free text (snapshot); the primary type is kept",
        ),
        ("status today", r"InvestorStatus", "current status of the investor: a snapshot"),
        (
            "declared preferences",
            r"Preferred.*|OtherInvestmentPreferences",
            "2024-25 snapshot; off in the base version, to enable only by configuration",
        ),
        (
            "activity and size as of today",
            r"AUM|DryPowder|Median.*|MostLikelyFundraisIng|MinFundSize|MaxFundSize|Total.*|LastInvestment.*|LastFinancingDebt.*|LastClosedFund.*",
            "snapshot measures: the size of an investor is rebuilt year by year from the dated rounds (investor_participations, timed)",
        ),
        TECHNICAL,
    ],
    "DealInvestorRelation": [
        ("names", r"InvestorName|InvestorFundName|InvestorWebsite", NAMES),
        ("investor's amount", r"InvestorInvestmentAmount", "almost always missing; the round's DealSize is used"),
        (
            "lead partner",
            r"LeadPartnerID|LeadPartnerName",
            "the investor's referent on the deal, the same link as PersonAffiliatedDealRelation, not who led the round",
        ),
        TECHNICAL,
    ],
    "PersonPositionRelation": [
        ("names and place", r"EntityName|EntityType|Location", f"{NAMES}; the type of the entity comes from Investor"),
        (
            "free-text title",
            r"FullTitle",
            'the same role as PositionLevel, in free text with combinations ("Co-Founder & CEO"): the level is the normalised version',
        ),
        ("current or not", r"IsCurrent", "a 2024-25 snapshot: never used"),
        TECHNICAL,
    ],
    "PersonAffiliatedFundRelation": [("names", r"InvestorName|FundName", NAMES), TECHNICAL],
    "CompanyBoardTeamRelation": [
        ("names and place", r"PersonName|RepresentingName|Location", NAMES),
        (
            "board details",
            r"IsOnBoard|RoleOnBoard|RepresentingID",
            "management and board count alike as the team; whom a board member represents is not used",
        ),
        ("current or not", r"IsCurrent", "a 2024-25 snapshot: never used"),
        TECHNICAL,
    ],
    "Person": [
        (
            "names, contacts, address",
            r"FullName|LastName|FirstName|MiddleName|Prefix|Location|AddressLine.|City|State_Province|PostCode|Country|GlobalRegion|GlobalSubRegion",
            f"{NAMES}, or contact details",
        ),
        (
            "primary company and position today",
            r"PrimaryCompany.*|PrimaryPosition.*",
            "the person's main role as of the extraction: a snapshot (roles come dated from PersonPositionRelation)",
        ),
        (
            "biography and education",
            r"Biography|University_Institution",
            "free text and education without dates: snapshots",
        ),
        (
            "role counters",
            r"CurrentPositionsCount|FormerPositionsCount|CurrentBoardSeatsCount|FormerBoardSeatsCount|CurrentAdvisoryRolesCount|FormerAdvisoryRolesCount|AffiliatedDealsCount|NumberOfAffiliatedFunds|RolesCount",
            "totals as of the extraction; the experience is rebuilt year by year from the dated roles (people.experience_events)",
        ),
        TECHNICAL,
    ],
    "Fund": [
        (
            "names, ids, place",
            r"FundName|FundFormerName|FundNo|FirstFund|Investor|InvestorWebsite|FundFamily|Domiciles|FundLocation|FundCity|FundState_Province|FundCountry|AdditionalNotes|SBICFund|FundAccessPoint",
            f"{NAMES}, or descriptive details; the managing firm comes from PersonAffiliatedFundRelation",
        ),
        (
            "status and counts today",
            r"FundStatus|TotalFundInvestments|TotalActiveFundInvestments",
            "snapshot of the fund",
        ),
        (
            "size and type",
            r"FundSize|NativeFundSize|NativeFundCurrency|FundSizeGroup|FundCategory|FundType|FundTargetSize.*",
            "not used by the base version; the size of an org is rebuilt from its dated rounds",
        ),
        (
            "close and open dates",
            r"CloseDate|OpenDate|TimeTakenToCloseFund",
            "the vintage dates the affiliation; could refine it later",
        ),
        ("declared preferences", r"Preferred.*|OtherInvestmentPreferences", "snapshot; off in the base version"),
        TECHNICAL,
    ],
}


def column_report(cfg: PanelConfig, table: str) -> pl.DataFrame:
    """Every column of a raw table, grouped: used (with purpose) or discarded (with reason).

    :return: One row per group: ``status`` (used, discarded, unclassified), ``group``,
        ``n``, ``columns``, ``reason``.
    """
    header = pl.read_csv(cfg.raw(f"{table}.csv"), n_rows=0, infer_schema_length=0).columns
    used = USED[table]
    rows = [("used", c, 1, "", used[c]) for c in header if c in used]
    rest = pl.DataFrame({"column": [c for c in header if c not in used]})
    assigned: set[str] = set()
    for group, pattern, reason in DISCARDED[table]:
        cols = [c for c in rest["column"].filter(rest["column"].str.contains(f"^(?:{pattern})$")) if c not in assigned]
        assigned.update(cols)
        if cols:
            rows.append(("discarded", group, len(cols), ", ".join(cols), reason))
    missing = [c for c in rest["column"] if c not in assigned]
    if missing:
        rows.append(("unclassified", "-", len(missing), ", ".join(missing), "no rule: add it to USED or DISCARDED"))
    absent = [c for c in used if c not in header]
    if absent:
        raise ValueError(f"{table}: columns read by the adapter but absent from the CSV: {absent}")
    return pl.DataFrame(rows, schema=["status", "group", "n", "columns", "reason"], orient="row")
