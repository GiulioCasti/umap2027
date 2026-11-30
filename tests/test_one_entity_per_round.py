"""one_entity_per_round: one case per criterion of the cascade."""

from datetime import date

import polars as pl

from pipeline.adapters.pitchbook import one_entity_per_round
from pipeline.config import PanelConfig

D0, D1, D = date(2020, 3, 1), date(2021, 1, 10), date(2022, 6, 1)
ROUNDS = pl.DataFrame({"round_id": ["Rx", "R0", "R", "R2"], "date": [D0, D1, D, D]})

# PersonID, DealID, RepresentingID, is_angel, is_lead
ROWS = [
    ("P1", "R", "A1", True, False), ("P1", "R", "V9", False, False),   # 1. institution before angel
    ("P2", "R", "V1", False, False), ("P2", "R", "V2", False, False),  # 2. position at V2 (V1 only from 2022)
    ("P3", "R0", "V2", False, False),                                  #    P3's earlier round for V2
    ("P3", "R", "V1", False, False), ("P3", "R", "V2", False, False),  # 3. represented V2 before
    ("P4", "R", "V1", False, False), ("P4", "R", "V4", False, True),   # 4. V4 led the round
    ("P5", "R", "V1", False, False), ("P5", "R", "V3", False, False),  # 5. V3 invested before, V1 never
    ("P6", "R2", "V1", False, False), ("P6", "R2", "V4", False, False),  # 6. nothing else: lowest id
]
TABLES = {
    "PersonPositionRelation": [
        ["PersonID", "EntityID", "StartDate", "EndDate"],
        ["P2", "V2", "01/15/2019", ""],
        ["P2", "V1", "03/01/2022", ""],
    ],
    "DealInvestorRelation": [["DealID", "InvestorID"], ["Rx", "V3"], ["R0", "V3"], ["R0", "V2"]],
}


def test_cascade(tmp_path):
    for name, lines in TABLES.items():
        (tmp_path / f"{name}.csv").write_text("\n".join(",".join(r) for r in lines) + "\n")
    rows = pl.DataFrame(ROWS, schema=["PersonID", "DealID", "RepresentingID", "is_angel", "is_lead"], orient="row").join(
        ROUNDS.rename({"round_id": "DealID"}), on="DealID"
    )
    kept = one_entity_per_round(PanelConfig(raw_dir=tmp_path), rows, ROUNDS)
    assert kept.height == 7
    chosen = dict(kept.filter(pl.col("DealID") != "R0").select("PersonID", "RepresentingID").iter_rows())
    assert chosen == {"P1": "V9", "P2": "V2", "P3": "V2", "P4": "V4", "P5": "V3", "P6": "V1"}
