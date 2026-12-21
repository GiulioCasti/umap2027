"""A tiny dataset already in the common schema: the fake adapter of the tests."""

from datetime import date, timedelta

import numpy as np
import polars as pl

from pipeline import schema


def make_tables() -> dict[str, pl.DataFrame]:
    """Three companies, four rounds, one VC partner (P1, fund O1) and one angel (P2).

    R1 (C1, 2021) P1 for O1 -> new; R2 (C9, 1 Jan 2022) P2 as angel, O1 also in it
    (org_rounds only); R3 (C1, 2022) P1 again -> person follow-on; R4 (C2, 2023) P1
    for O1 -> new. C9 has the same attributes as C2.
    """
    S = schema.SCHEMA
    rounds = (
        pl.DataFrame(
            {
                "round_id": ["R1", "R2", "R3", "R4"],
                "company_id": ["C1", "C9", "C1", "C2"],
                "date": [date(2021, 3, 10), date(2022, 1, 1), date(2022, 5, 2), date(2023, 6, 1)],
                "stage": ["Seed", "Angel", "Early", "Seed"],
                "amount": [1.5, None, 4.0, 2.0],
                "date_quality": ["declared", "jan1", "declared", "declared"],
            }
        )
        .with_columns(schema.quarter_of(pl.col("date")).alias("quarter"))
        .select(list(S["rounds"]))
    )
    companies = pl.DataFrame(
        {
            "company_id": ["C1", "C2", "C9"],
            "sector": ["IT", "B2C", "B2C"],
            "industry_group": ["Software", "Retail", "Retail"],
            "industry_code": ["SaaS", "Shops", "Shops"],
            "verticals": [["FinTech"], [], []],
            "country": ["Italy", "France", "France"],
            "year_founded": [2019, None, None],
        },
        schema=S["companies"],
    )
    people = pl.DataFrame({"person_id": ["P1", "P2"], "n_angel_rounds": [0, 1], "n_other_rounds": [3, 0]})
    orgs = pl.DataFrame(
        {"org_id": ["O1"], "org_type": ["Venture Capital"], "org_category": ["Venture Capital"], "year_founded": [2010]}
    )
    person_rounds = pl.DataFrame(
        {
            "person_id": ["P1", "P2", "P1", "P1"],
            "round_id": ["R1", "R2", "R3", "R4"],
            "date": [date(2021, 3, 10), date(2022, 1, 1), date(2022, 5, 2), date(2023, 6, 1)],
            "entity_id": ["O1", "A2", "O1", "O1"],
            "org_id": ["O1", None, "O1", "O1"],
            "is_angel": [False, True, False, False],
            "is_lead": [True, False, False, False],
        },
        schema=S["person_rounds"],
    )
    org_rounds = pl.DataFrame(
        {
            "org_id": ["O1", "O1", "O1", "O1"],
            "round_id": ["R1", "R2", "R3", "R4"],
            "date": [date(2021, 3, 10), date(2022, 1, 1), date(2022, 5, 2), date(2023, 6, 1)],
            "fund_ids": [["F1"], [], [], ["F1"]],
            "is_lead": [True, False, False, True],
        },
        schema=S["org_rounds"],
    )
    affiliations = pl.DataFrame(
        {
            "person_id": ["P1", "P1"],
            "org_id": ["O1", "O1"],
            "start_year": [2015, None],
            "end_year": [None, None],
            "date_quality": ["declared", "undated"],
            "role": ["Principal", "Partner"],
        },
        schema=S["affiliations"],
    )
    org_years = pl.DataFrame(
        {
            "org_id": ["O1", "O1", "O1"],
            "year": [2021, 2022, 2023],
            "n_investments": [10, 14, 20],
            "median_round_amount": [1.5, 2.0, 2.0],
        },
        schema=S["org_years"],
    )
    startups = pl.DataFrame(
        {
            "round_id": ["R1", "R2", "R3", "R4"],
            "path": ["first", "first", "other", "non_vc"],
            "team_size": [2, None, 3, 1],
        },
        schema=S["startups"],
    )
    return {
        "rounds": rounds,
        "uncompleted_rounds": rounds.clear(),
        "uncompleted_people": pl.DataFrame(schema=S["uncompleted_people"]),
        "companies": companies,
        "people": people,
        "orgs": orgs,
        "person_rounds": person_rounds,
        "org_rounds": org_rounds,
        "affiliations": affiliations,
        "org_years": org_years,
        "startups": startups,
    }


def make_random_tables(seed: int = 0) -> dict[str, pl.DataFrame]:
    """A larger random dataset, already in the common schema, for the models' tests.

    80 companies (industry groups A-D, three countries), 400 rounds in 2018-2024 (never on
    1 January), 6 VC funds, 30 people: 25 partners of a fund (person i -> fund i % 6), 5 angels.
    Each person has a favourite group and ~25 rounds, 80% of them in it; a fund takes part in
    its partners' rounds plus 30 random ones (the co-investors of the network). 40 uncompleted rounds.
    """
    S = schema.SCHEMA
    rng = np.random.default_rng(seed)
    groups, countries = ["A", "B", "C", "D"], ["Italy", "France", "Spain"]
    n_comp, n_rounds, n_people, n_orgs = 80, 400, 30, 6
    companies = pl.DataFrame(
        {
            "company_id": [f"C{i}" for i in range(n_comp)],
            "sector": ["X"] * n_comp,
            "industry_group": rng.choice(groups, n_comp).tolist(),
            "industry_code": ["x"] * n_comp,
            "verticals": [[] for _ in range(n_comp)],
            "country": rng.choice(countries, n_comp).tolist(),
            "year_founded": rng.integers(2012, 2018, n_comp).tolist(),
        },
        schema=S["companies"],
    )
    days = rng.integers(0, (date(2024, 12, 31) - date(2018, 1, 2)).days, n_rounds)
    dates = [date(2018, 1, 2) + timedelta(days=int(d)) for d in days]
    dates = [d + timedelta(days=1) if (d.month, d.day) == (1, 1) else d for d in dates]
    amounts = np.round(rng.lognormal(1.0, 1.0, n_rounds), 2)
    rounds = (
        pl.DataFrame(
            {
                "round_id": [f"R{i}" for i in range(n_rounds)],
                "company_id": rng.choice(companies["company_id"].to_list(), n_rounds).tolist(),
                "date": dates,
                "stage": rng.choice(["Seed", "Early", "Later"], n_rounds).tolist(),
                "amount": [None if rng.random() < 0.2 else float(a) for a in amounts],
                "date_quality": ["declared"] * n_rounds,
            },
            schema_overrides={"amount": pl.Float64},
        )
        .with_columns(schema.quarter_of(pl.col("date")).alias("quarter"))
        .select(list(S["rounds"]))
    )
    group_of = dict(zip(companies["company_id"], companies["industry_group"], strict=True))
    round_group = np.array([group_of[c] for c in rounds["company_id"]])
    orgs = pl.DataFrame(
        {
            "org_id": [f"O{i}" for i in range(n_orgs)],
            "org_type": ["Venture Capital"] * n_orgs,
            "org_category": ["Venture Capital"] * n_orgs,
            "year_founded": [2010] * n_orgs,
        },
        schema=S["orgs"],
    )
    pr_rows = []
    for p in range(n_people):
        taste, angel = groups[p % 4], p >= 25
        liked, other = np.flatnonzero(round_group == taste), np.flatnonzero(round_group != taste)
        picks = np.unique(np.r_[rng.choice(liked, 20, replace=False), rng.choice(other, 5, replace=False)])
        org = None if angel else f"O{p % n_orgs}"
        for r in picks:
            pr_rows.append((f"P{p}", f"R{r}", dates[r], f"A{p}" if angel else org, org, angel, False))
    person_rounds = pl.DataFrame(pr_rows, schema=S["person_rounds"], orient="row")
    funds = person_rounds.drop_nulls("org_id").select("org_id", "round_id").unique()
    extra = pl.DataFrame(
        {
            "org_id": [f"O{o}" for o in range(n_orgs) for _ in range(30)],
            "round_id": [f"R{r}" for _ in range(n_orgs) for r in rng.choice(n_rounds, 30, replace=False)],
        }
    )
    org_rounds = (
        pl.concat([funds, extra])
        .unique()
        .join(rounds.select("round_id", "date"), on="round_id")
        .with_columns(pl.lit([], dtype=pl.List(pl.String)).alias("fund_ids"), pl.lit(False).alias("is_lead"))
        .select(list(S["org_rounds"]))
        .sort("org_id", "round_id")
    )
    vc = [f"P{p}" for p in range(25)]
    affiliations = pl.DataFrame(
        {
            "person_id": vc,
            "org_id": [f"O{p % n_orgs}" for p in range(25)],
            "start_year": [2015] * 25,
            "end_year": [None] * 25,
            "date_quality": ["declared"] * 25,
            "role": ["Partner"] * 25,
        },
        schema=S["affiliations"],
    )
    org_years = (
        org_rounds.join(rounds.select("round_id", "amount"), on="round_id")
        .join(pl.DataFrame({"year": list(range(2018, 2025))}), how="cross")
        .filter(pl.col("date").dt.year() <= pl.col("year"))
        .group_by("org_id", "year")
        .agg(pl.len().cast(pl.Int64).alias("n_investments"), pl.col("amount").median().alias("median_round_amount"))
        .select(list(S["org_years"]))
        .sort("org_id", "year")
    )
    counts = person_rounds.group_by("person_id").agg(
        pl.col("is_angel").sum().cast(pl.Int64).alias("n_angel_rounds"),
        (~pl.col("is_angel")).sum().cast(pl.Int64).alias("n_other_rounds"),
    )
    people = (
        pl.DataFrame({"person_id": [f"P{p}" for p in range(n_people)]})
        .join(counts, on="person_id")
        .select(list(S["people"]))
    )
    size = rng.integers(1, 8, n_rounds)
    startups = pl.DataFrame(
        {
            "round_id": rounds["round_id"],
            "path": rng.choice(list(schema.PATHS), n_rounds).tolist(),
            "team_size": [None if rng.random() < 0.1 else int(x) for x in size],
        },
        schema=S["startups"],
    )
    # 40 uncompleted rounds: copies of rounds one quarter later, where the company closed nothing in that quarter
    uncompleted = (
        rounds.filter(pl.col("amount").is_not_null() & (pl.col("date") < date(2024, 9, 1)))
        .with_columns(pl.format("U{}", "round_id").alias("round_id"), pl.col("date").dt.offset_by("3mo"))
        .with_columns(schema.quarter_of(pl.col("date")).alias("quarter"))
        .filter(~((pl.col("date").dt.month() == 1) & (pl.col("date").dt.day() == 1)))
        .join(rounds, on=["company_id", "quarter"], how="anti")
        .head(40)
    )
    startups = pl.concat(
        [
            startups,
            startups.with_columns(pl.format("U{}", "round_id").alias("round_id")).join(
                uncompleted, on="round_id", how="semi"
            ),
        ]
    )
    t = {
        "rounds": rounds,
        "uncompleted_rounds": uncompleted,
        "uncompleted_people": pl.DataFrame({"person_id": ["P0"], "round_id": [uncompleted["round_id"][0]]}),
        "companies": companies,
        "people": people,
        "orgs": orgs,
        "person_rounds": person_rounds,
        "org_rounds": org_rounds,
        "affiliations": affiliations,
        "org_years": org_years,
        "startups": startups,
    }
    schema.validate(t)
    return t


def _random_pipeline() -> dict:
    from pipeline.config import apply_override, load_pipeline_config

    return apply_override(
        load_pipeline_config(),
        {
            "windows": {
                "W1": {"T": 2022, "start": "2022-01-01", "end": "2023-12-31"},
                "W2": {"T": 2024, "start": "2024-01-01", "end": "2024-12-31"},
            },
            "events": {
                "past_years": 3,
                "validation_months": [7, 8, 9, 10, 11, 12],
                "min_history": 1,
                "exclude_jan1_rounds": True,
            },
            "features": {"history": {"years": None, "max_len": {"person": 6, "org": 6, "network": 6}}},
            "candidates": {"train_sampler": {"n_candidates": 9}},
            "evaluation": {"bootstrap": 100},
            "models": {
                "LightGBM": {
                    "params": {"n_estimators": 10, "num_leaves": 7, "min_data_in_leaf": 1},
                    "space": {
                        "n_estimators": {"values": [5, 10]},
                        "num_leaves": {"values": [7]},
                        "learning_rate": {"values": [0.1]},
                        "min_data_in_leaf": {"values": [1]},
                        "objective": {"values": ["lambdarank", "rank_xendcg"]},
                    },
                },
                "AttentionMoE": {
                    "params": {
                        "d_model": 8,
                        "layers": 1,
                        "heads": 2,
                        "max_epochs": 2,
                        "warmup_epochs": 1,
                        "batch_size": 8,
                    },
                    "space": {
                        "d_model": {"values": [8]},
                        "layers": {"values": [1]},
                        "lr": {"values": [0.001]},
                        "dropout": {"values": [0.1]},
                        "weight_decay": {"values": [0.0001]},
                    },
                },
                "Attention": {
                    "params": {
                        "d_model": 8,
                        "layers": 1,
                        "heads": 2,
                        "max_epochs": 2,
                        "batch_size": 8,
                    },
                    "space": {
                        "d_model": {"values": [8]},
                        "layers": {"values": [1]},
                        "lr": {"values": [0.001]},
                        "dropout": {"values": [0.1]},
                        "weight_decay": {"values": [0.0001]},
                    },
                },
            },
            "sweeps": {
                "search": {
                    "window": "W1",
                    "method": "bayes",
                    "runs": {"LightGBM": 3, "AttentionMoE": 1, "Attention": 1},
                },
                "cap": {
                    "model": "AttentionMoE",
                    "window": "W1",
                    "windows": ["W1"],
                    "values": [2, 4],
                    "ablation": "network",
                },
                "experiments": {
                    "windows": ["W1"],
                    "ablations": ["person", "org", "network", "market"],
                    "ablation_models": ["LightGBM", "AttentionMoE"],
                    "train_only_models": ["LightGBM"],
                },
            },
            "seeds": {
                "models": [0, 1],
                "search": 7,
            },  # two seeds: every list of runs and metric with more than one, fast
        },
    )


#: The real configuration with windows, splits, samplers and seeds fitted to :func:`make_random_tables`.
RANDOM_PIPELINE = _random_pipeline()
